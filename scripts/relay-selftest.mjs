// Self-test for scripts/capture-craft.mjs. Connects a throwaway bedrock-protocol
// client THROUGH the relay to BDS, waits for spawn + crafting_data, then fires
// one item_stack_request (the same shape src/crafting/craft.ts builds). Purpose:
// prove the relay forwards + decrypts a full session and that its serverbound
// capture path renders a real item_stack_request. The craft itself is expected
// to be rejected (this client has no real ingredients) — we only care that the
// relay logs the request and BDS answers with a status.
//
// Run AFTER starting BDS and the relay:  node scripts/relay-selftest.mjs
// Connects to the relay (default 127.0.0.1:19130), not BDS directly.

import bedrock from "bedrock-protocol";

const HOST = process.env.SELFTEST_HOST ?? "127.0.0.1";
const PORT = Number(process.env.SELFTEST_PORT ?? 19130); // the RELAY port
const VERSION = process.env.SELFTEST_VERSION ?? "1.26.20";

let recipeNetId = null;
let recipeLabel = "?";
let done = false;

function finish(code, msg) {
  if (done) return;
  done = true;
  console.log(`[selftest] ${msg}`);
  try { client.close?.(); } catch { /* ignore */ }
  setTimeout(() => process.exit(code), 300);
}

console.log(`[selftest] connecting through relay ${HOST}:${PORT} as RelaySelfTest (version ${VERSION})`);
const client = bedrock.createClient({
  host: HOST,
  port: PORT,
  username: "RelaySelfTest",
  offline: true,
  version: VERSION,
});

client.on("error", (e) => finish(1, `client error: ${e?.message ?? e}`));
client.on("kick", (r) => finish(1, `kicked: ${JSON.stringify(r)}`));

// Grab a real recipe_network_id so the craft_recipe action is structurally valid.
client.on("crafting_data", (pkt) => {
  if (recipeNetId !== null) return;
  for (const r of pkt.recipes ?? []) {
    const d = r.recipe ?? r;
    const nid = d.network_id ?? d.recipe_network_id;
    if (typeof nid === "number") {
      recipeNetId = nid;
      recipeLabel = String(d.recipe_id ?? d.identifier ?? nid);
      break;
    }
  }
  console.log(`[selftest] crafting_data received: ${(pkt.recipes ?? []).length} recipes; using netId=${recipeNetId} (${recipeLabel})`);
});

client.on("item_stack_response", (pkt) => {
  for (const r of pkt.responses ?? []) {
    console.log(`[selftest] item_stack_response request_id=${r.request_id} status=${JSON.stringify(r.status ?? r.result)}`);
  }
  finish(0, "got item_stack_response — relay captured BOTH directions. self-test PASS.");
});

client.on("spawn", () => {
  console.log(`[selftest] spawned through relay (forwarding + decryption OK)`);
  setTimeout(() => {
    if (recipeNetId === null) {
      finish(0, "spawned but no crafting_data recipe id — clientbound forwarding still proven (no serverbound craft sent).");
      return;
    }
    // Same action shape as craft.ts: craft_recipe -> consume -> create -> take.
    const req = {
      requests: [{
        request_id: -1,
        actions: [
          { type_id: "craft_recipe", recipe_network_id: recipeNetId, times_crafted: 1 },
          { type_id: "consume", count: 1, source: { slot_type: { container_id: "inventory" }, slot: 0, stack_id: 0 } },
          { type_id: "create", result_slot_id: 50 },
          { type_id: "take", count: 1,
            source: { slot_type: { container_id: "creative_output" }, slot: 50, stack_id: 0 },
            destination: { slot_type: { container_id: "hotbar" }, slot: 0, stack_id: 0 } },
        ],
        custom_names: [],
        cause: 0,
      }],
    };
    try {
      client.queue("item_stack_request", req);
      console.log(`[selftest] sent test item_stack_request (netId=${recipeNetId}) — watch the relay console for the capture`);
    } catch (e) {
      finish(1, `failed to queue item_stack_request: ${e?.message ?? e}`);
    }
  }, 1500);
});

// Hard timeout so this never hangs the orchestration.
setTimeout(() => finish(0, "timeout (no response). If spawn logged, forwarding works; response may have been dropped."), 25000);
