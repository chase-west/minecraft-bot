// One-shot packet-capture relay for fixing survival crafting.
//
// Sits between a REAL Minecraft Bedrock client and the local BDS server and logs
// every item_stack_request the client sends (plus the server's item_stack_response,
// container_open, and the crafting-table right-click). We use this to read the
// exact action list / container_id / slot numbers / stack_id a vanilla client
// uses when crafting, then make src/crafting/craft.ts emit the same structure.
//
//   real client  ->  this relay (LISTEN_PORT)  ->  BDS (BDS_PORT)
//
// Why a relay and not schema-reading: BDS rejects our hand-built request with
// status 7 (InvalidCraftRequest) — the request SHAPE is wrong in a way the
// protocol schema doesn't reveal (which container the consume references, the
// grid slot numbers, the exact action order). Only a real client knows.
//
// Run:  node scripts/capture-craft.mjs
// Then in the real client, Add Server <thisMachineIP>:19130 and join, craft
// oak_planks (2x2, no table), then a wooden_pickaxe at a crafting table.
// Captures land in data/capture/ (gitignored) and print to the console.
//
// IMPORTANT (Windows): the retail Minecraft client is sandboxed and cannot reach
// 127.0.0.1 by default. See the loopback-exemption note printed at startup.

import bedrock from "bedrock-protocol";
import { mkdirSync, appendFileSync, writeFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, "..");

// ----- config (env-overridable) ---------------------------------------------
const LISTEN_PORT = Number(process.env.CAPTURE_LISTEN_PORT ?? 19130);
const BDS_HOST = process.env.CAPTURE_BDS_HOST ?? "127.0.0.1";
const BDS_PORT = Number(process.env.CAPTURE_BDS_PORT ?? 19132);
// Highest version bedrock-protocol@3.56 has data for. The 1.26.21 client speaks a
// protocol that is either identical to this (a patch that didn't bump it) or one
// number higher; either way the item_stack_request wire format is unchanged.
const VERSION = process.env.CAPTURE_VERSION ?? "1.26.20";
// Force the handshake accept-check to pass for a newer client. serverPlayer.js
// rejects with failed_spawn when options.protocolVersion < clientVersion; a huge
// value makes that comparison always false so any client is accepted. The
// serializer still uses the VERSION string above, so packets parse with 1.26.20
// schemas (correct for this protocol family).
const ACCEPT_PROTOCOL = Number(process.env.CAPTURE_ACCEPT_PROTOCOL ?? 999999);
// Client-facing auth mode. true (default): the relay does NOT ask the client to
// log in (accepts its self-asserted identity). false: the client logs in for
// real (Xbox). A retail client may need false if the offline auth-token path
// (26.10+ MCToken format) fails to decode. BDS upstream stays offline regardless.
const CLIENT_OFFLINE = (process.env.CAPTURE_CLIENT_OFFLINE ?? "true").toLowerCase() !== "false";
// Optionally spoof the protocol/version advertised in the server-list ping. Set
// these if the retail client refuses to show the relay as joinable ("outdated
// server") — point it at the client's own protocol number once known.
const ADVERTISE_PROTOCOL = process.env.CAPTURE_ADVERTISE_PROTOCOL;
const ADVERTISE_VERSION = process.env.CAPTURE_ADVERTISE_VERSION;

const OUT_DIR = resolve(ROOT, "data", "capture");
mkdirSync(OUT_DIR, { recursive: true });
const stamp = new Date().toISOString().replace(/[:.]/g, "-");
const JSONL = resolve(OUT_DIR, `craft-capture-${stamp}.jsonl`);

// JSON.stringify replacer: BigInt -> string so logging never throws.
const jsonSafe = (_k, v) => (typeof v === "bigint" ? v.toString() : v);

// Tee ALL console output to a fixed-name debug file so the diagnostics are
// readable no matter how the relay was launched (no shell redirection needed).
const DBG = resolve(OUT_DIR, "relay-debug.log");
writeFileSync(DBG, `# relay-debug ${new Date().toISOString()}\n`);
function teeFile(line) { try { appendFileSync(DBG, line + "\n"); } catch { /* ignore */ } }
const _origLog = console.log.bind(console);
const _origErr = console.error.bind(console);
const fmt = (args) => args.map((a) => (typeof a === "string" ? a : (() => { try { return JSON.stringify(a, jsonSafe); } catch { return String(a); } })())).join(" ");
console.log = (...args) => { teeFile(fmt(args)); _origLog(...args); };
console.error = (...args) => { teeFile("ERR " + fmt(args)); _origErr(...args); };

// Also tee stderr (where bedrock-protocol's `debug` module and uncaught errors
// go) into the same file, and enable its debug namespace so the EXACT auth
// exception in serverPlayer.onLogin is captured. Noisy if a full session
// succeeds, but the login-failure case we're chasing is short.
try { (await import("debug")).default.enable("minecraft-protocol"); } catch { /* not resolvable */ }
const _origStderrWrite = process.stderr.write.bind(process.stderr);
process.stderr.write = (chunk, ...rest) => {
  try { appendFileSync(DBG, typeof chunk === "string" ? chunk : chunk.toString()); } catch { /* ignore */ }
  return _origStderrWrite(chunk, ...rest);
};

let craftSeq = 0;
function persist(kind, params) {
  const rec = { t: new Date().toISOString(), kind, params };
  appendFileSync(JSONL, JSON.stringify(rec, jsonSafe) + "\n");
  return rec;
}

// Dependency-free JWT payload decode (no signature check). A JWT is
// header.payload.signature in base64url; we only want the payload object.
function jwtPayload(token) {
  if (typeof token !== "string") return {};
  const t = token.replace(/^MCToken\s+/i, "").trim();
  const seg = t.split(".")[1];
  if (!seg) return {};
  for (const enc of ["base64url", "base64"]) {
    try {
      const o = JSON.parse(Buffer.from(seg, enc).toString("utf8"));
      if (o && typeof o === "object") return o;
    } catch { /* try next */ }
  }
  return {};
}

const SLOT_TYPE_NAMES = {
  7: "container", 12: "hotbar_and_inventory", 13: "crafting_input", 14: "crafting_output",
  28: "hotbar", 29: "inventory", 59: "cursor", 60: "creative_output",
};
function slotLabel(info) {
  if (!info) return "-";
  const cid = info.slot_type?.container_id;
  const name = typeof cid === "number" ? `${cid}(${SLOT_TYPE_NAMES[cid] ?? "?"})` : `${cid}`;
  const dyn = info.slot_type?.dynamic_container_id;
  const dynStr = dyn === undefined || dyn === null ? "" : ` dyn=${dyn}`;
  return `${name}[slot=${info.slot} stack_id=${info.stack_id}${dynStr}]`;
}

// Pretty-print one item_stack_request so the action sequence is obvious at a glance.
function summarizeRequest(pkt) {
  const lines = [];
  for (const req of pkt.requests ?? []) {
    lines.push(`  request_id=${req.request_id}  cause=${req.cause}  custom_names=${JSON.stringify(req.custom_names ?? [])}`);
    for (const [i, a] of (req.actions ?? []).entries()) {
      const t = a.type_id;
      let detail = "";
      if (t === "craft_recipe" || t === "craft_recipe_auto" || t === "optional" || t === "craft_grindstone_request") {
        detail = `recipe_network_id=${a.recipe_network_id} times_crafted=${a.times_crafted ?? a.times_crafted_2 ?? "-"}`;
      } else if (t === "craft_creative") {
        detail = `item_id=${a.item_id} times_crafted=${a.times_crafted}`;
      } else if (t === "create") {
        detail = `result_slot_id=${a.result_slot_id}`;
      } else if (t === "consume" || t === "destroy") {
        detail = `count=${a.count} source=${slotLabel(a.source)}`;
      } else if (t === "take" || t === "place" || t === "place_in_container" || t === "take_out_container") {
        detail = `count=${a.count} source=${slotLabel(a.source)} dest=${slotLabel(a.destination)}`;
      } else if (t === "swap") {
        detail = `source=${slotLabel(a.source)} dest=${slotLabel(a.destination)}`;
      } else if (t === "mine_block") {
        detail = `hotbar_slot=${a.hotbar_slot} network_id=${a.network_id}`;
      }
      lines.push(`    [${i}] ${t}  ${detail}`);
    }
  }
  return lines.join("\n");
}

console.log(`
============================================================
 CRAFT CAPTURE RELAY
 listen  : 0.0.0.0:${LISTEN_PORT}   (point your client here)
 forward : ${BDS_HOST}:${BDS_PORT}  (your BDS)
 version : ${VERSION}  accept-any-client=${ACCEPT_PROTOCOL}  client-offline=${CLIENT_OFFLINE}
 capture : ${JSONL}
------------------------------------------------------------
 WINDOWS LOOPBACK: the retail Minecraft client cannot reach
 127.0.0.1 unless you run (admin PowerShell), then restart MC:
   CheckNetIsolation LoopbackExempt -a -n="Microsoft.MinecraftUWP_8wekyb3d8bbwe"
 In Minecraft: Servers tab -> Add Server -> this machine's IP
 (try 127.0.0.1 first; if it won't connect use your LAN IP) port ${LISTEN_PORT}.
============================================================
`);

const relay = new bedrock.Relay({
  version: VERSION,
  host: "0.0.0.0",
  port: LISTEN_PORT,
  offline: CLIENT_OFFLINE,             // client-facing auth (env CAPTURE_CLIENT_OFFLINE)
  destination: { host: BDS_HOST, port: BDS_PORT, offline: true }, // BDS is online-mode=false
  omitParseErrors: true,               // survive any 1.26.21 packet we can't parse
  logging: false,                      // we do our own targeted logging
});

// Capture bedrock-protocol's internal relay/server log (incl. "Kicked ... <reason>")
// without needing the DEBUG env var. conLog is what serverPlayer.disconnect uses.
relay.conLog = (...a) => console.log("[bp]", ...a);

// Accept a client whose protocol is newer than our data (1.26.21 > 1.26.20).
relay.options.protocolVersion = ACCEPT_PROTOCOL;
if (ADVERTISE_PROTOCOL && relay.advertisement) relay.advertisement.protocol = Number(ADVERTISE_PROTOCOL);
if (ADVERTISE_VERSION && relay.advertisement) relay.advertisement.version = ADVERTISE_VERSION;

const PACKETS_OF_INTEREST = new Set([
  "item_stack_request",     // serverbound  <- THE capture target
  "item_stack_response",    // clientbound  -> status (ok / 7)
  "container_open",         // clientbound  -> table window id/type
  "container_close",
]);

relay.on("connect", (player) => {
  console.log(`[relay] client connecting from ${player.connection?.address ?? "?"}`);

  // --- diagnostics: surface exactly how far login gets and why it stops ---
  // Wrap disconnect / sendDisconnectStatus so the real reason is printed even
  // when bedrock-protocol would only send it to the client (e.g. auth errors).
  const origDisconnect = player.disconnect?.bind(player);
  if (origDisconnect) {
    player.disconnect = (reason, ...rest) => {
      console.log(`[relay] !! disconnecting client: ${reason}`);
      return origDisconnect(reason, ...rest);
    };
  }
  const origSDS = player.sendDisconnectStatus?.bind(player);
  if (origSDS) {
    player.sendDisconnectStatus = (status) => {
      console.log(`[relay] !! sendDisconnectStatus: ${status} (failed_spawn=client too new, failed_client=too old)`);
      return origSDS(status);
    };
  }
  player.on("loggingIn", (body) => {
    const proto = body?.params?.protocol_version;
    console.log(`[relay] .. login packet received (client protocol=${proto}) — decoding auth chain`);
  });

  // bedrock-protocol 3.56 crashes decoding a RETAIL 26.10+ OIDC "MCToken"
  // (parseTokenData -> getDER(undefined) because the real token has no x5u JWT
  // header). We MITM our own client, so we don't need to verify it — just pull
  // its public key (for encryption) and name. Decode without verifying.
  player.decodeLoginJWT = (authTokens, skinTokens, authToken = "") => {
    const payloads = [];
    if (Array.isArray(authTokens)) for (const t of authTokens) if (t) payloads.push(jwtPayload(t));
    if (authToken) payloads.push(jwtPayload(authToken));
    let key, displayName, identity, xuid;
    for (const p of payloads) {
      key = key || p.identityPublicKey || p.cpk || p.clientPublicKey;
      displayName = displayName || p.xname || p.displayName || p.extraData?.displayName;
      identity = identity || p.identity || p.extraData?.identity || p.sub;
      xuid = xuid || p.xid || p.XUID || p.xuid || p.extraData?.XUID;
    }
    const skinData = jwtPayload(skinTokens);
    displayName = displayName || skinData.ThirdPartyName || "RelayClient";
    console.log(`[relay] decodeLoginJWT(custom): keyFound=${!!key} name=${displayName} identity=${identity} xuid=${xuid} payloadKeys=${JSON.stringify(payloads.map((p) => Object.keys(p)))}`);
    if (!key) console.log(`[relay] WARN no client public key in token — encryption will fail. payloads=${JSON.stringify(payloads)}`);
    return { key, userData: { extraData: { displayName, identity, XUID: xuid ?? "0" } }, skinData };
  };
  player.on("close", (reason) => console.log(`[relay] client connection closed: ${JSON.stringify(reason)}`));
  player.on("error", (e) => console.log(`[relay] client error: ${e?.message ?? e}`));

  player.on("login", () => {
    // player.version is the client's real protocol number — this empirically
    // reveals what 1.26.21 negotiates (e.g. 975 == same as 1.26.20, or higher).
    console.log(`[relay] client logged in: name=${player.profile?.name} CLIENT_PROTOCOL=${player.version}`);
    persist("client_login", { name: player.profile?.name, protocol_version: player.version });
  });

  // Client -> Proxy -> Backend (this is where item_stack_request lives).
  player.on("serverbound", ({ name, params }) => {
    if (name === "item_stack_request") {
      const n = ++craftSeq;
      persist("item_stack_request", params);
      console.log(`\n>>> [#${n}] item_stack_request (client -> server)`);
      console.log(summarizeRequest(params));
      console.log(`    (full JSON appended to ${JSONL})`);
    } else if (name === "inventory_transaction") {
      // Catches the crafting-table right-click (item_use / click_block) so we can
      // compare container.ts's open dance against the real one.
      const td = params?.transaction?.transaction_data;
      if (td && (td.action_type === "click_block" || td.action_type === 0)) {
        persist("inventory_transaction.item_use", params);
        console.log(`[relay] inventory_transaction item_use (block click) at ${JSON.stringify(td.block_position ?? td.position)}`);
      }
    }
  });

  // Backend -> Proxy -> Client (status responses, container opens).
  player.on("clientbound", ({ name, params }) => {
    if (!PACKETS_OF_INTEREST.has(name)) return;
    if (name === "item_stack_request") return; // serverbound handled above
    persist(name, params);
    if (name === "item_stack_response") {
      for (const r of params.responses ?? []) {
        const status = r.status ?? r.result;
        console.log(`<<< item_stack_response request_id=${r.request_id} status=${JSON.stringify(status)}`);
      }
    } else if (name === "container_open") {
      console.log(`[relay] container_open window_id=${params.window_id} type=${params.window_type} pos=${JSON.stringify(params.position ?? params.coordinates)}`);
    } else if (name === "container_close") {
      console.log(`[relay] container_close window_id=${params.window_id}`);
    }
  });
});

relay.on("join", (player, server) => {
  console.log(`[relay] proxy fully wired (client <-> BDS). Go craft now.`);
});

relay.on("error", (err) => console.error(`[relay] error:`, err?.message ?? err));

try {
  await relay.listen();
  console.log(`[relay] listening on 0.0.0.0:${LISTEN_PORT} -> ${BDS_HOST}:${BDS_PORT} ...`);
} catch (e) {
  console.error(`[relay] FAILED to bind 0.0.0.0:${LISTEN_PORT}: ${e?.message ?? e}`);
  console.error(`[relay] another relay is probably still running on ${LISTEN_PORT}. Stop it (Ctrl+C its window) and retry.`);
  process.exit(1);
}

// Snapshot the recipe table once so we can map recipe_network_id -> name when
// reading the capture (the craft_recipe action only carries the numeric id).
relay.on("connect", (player) => {
  let dumped = false;
  player.on("clientbound", ({ name, params }) => {
    if (name !== "crafting_data" || dumped) return;
    dumped = true;
    const recipes = params.recipes ?? [];
    const out = resolve(OUT_DIR, `crafting_data-${stamp}.json`);
    writeFileSync(out, JSON.stringify(recipes, jsonSafe, 1));
    console.log(`[relay] crafting_data captured: ${recipes.length} recipes -> ${out}`);
  });
});

process.on("SIGINT", () => {
  console.log(`\n[relay] shutting down. capture: ${JSONL}`);
  try { relay.close(); } catch { /* ignore */ }
  process.exit(0);
});
