// Live verification of the crafting fix. Connects a throwaway client directly to
// BDS, loads the item palette + recipe registry exactly like the bot, then drives
// the REAL src/crafting/craft.ts to craft oak_planks and sticks. Logs the server
// status so we can confirm 7 -> ok without running the whole agent.
//
// Run (BDS must be up):  node --import tsx scripts/verify-craft.ts
// Then in the BDS console:  give CraftVerify oak_log 16
//
// Expect: "planks result: {\"crafted\":true}" and "sticks result: {\"crafted\":true}".

import bedrock from "bedrock-protocol";
import { RecipeRegistry } from "../src/crafting/registry.js";
import { craft, attachCraftResponses } from "../src/crafting/craft.js";
import { nextRequestId } from "../src/crafting/request_id.js";

const HOST = process.env.VERIFY_HOST ?? "127.0.0.1";
const PORT = Number(process.env.VERIFY_PORT ?? 19132);
const VERSION = process.env.VERIFY_VERSION ?? "1.26.20";
const USERNAME = process.env.VERIFY_USERNAME ?? "CraftVerify";

const itemNames = new Map<number, string>();
// Minimal World stand-in: craft() only reads world.inventory; registry reads itemNames.
const world: any = { inventory: new Map<number, any>(), itemNames };

const client: any = bedrock.createClient({ host: HOST, port: PORT, username: USERNAME, offline: true, version: VERSION as any });
const registry = new RecipeRegistry();
registry.attach(client, world);
attachCraftResponses(client);

function loadPalette(itemstates: any): void {
  if (!Array.isArray(itemstates)) return;
  for (const s of itemstates) {
    if (s?.name && typeof s.runtime_id === "number") itemNames.set(s.runtime_id, String(s.name).replace(/^minecraft:/, ""));
  }
}
client.on("item_registry", (pkt: any) => { loadPalette(pkt.itemstates ?? pkt.items); console.log(`[verify] item palette: ${itemNames.size} names`); });
client.on("start_game", (pkt: any) => {
  loadPalette(pkt.itemstates);
  // Post-spawn handshake, identical to the bot's perception.ts start_game handler.
  // Without it BDS keeps the player "still loading" and drops/rejects actions —
  // which would make any craft fail with status 7 regardless of correctness.
  try {
    client.queue("serverbound_loading_screen", { type: 1 });
    client.queue("serverbound_loading_screen", { type: 2 });
    client.queue("interact", { action_id: "mouse_over_entity", target_entity_id: 0n, position: { x: 0, y: 0, z: 0 } });
    console.log("[verify] sent post-spawn handshake");
  } catch (e: any) { console.log(`[verify] handshake failed: ${e?.message ?? e}`); }
});

function setSlot(slot: number, it: any): void {
  if (!it || it.network_id === 0 || it.count === 0) { world.inventory.delete(slot); return; }
  world.inventory.set(slot, {
    networkId: it.network_id,
    count: it.count,
    name: it.name ?? itemNames.get(it.network_id),
    stackId: it.has_stack_id ? it.stack_id : undefined,
  });
}
client.on("inventory_content", (pkt: any) => {
  if (pkt.window_id !== 0 && pkt.window_id !== "inventory") return;
  world.inventory.clear();
  (pkt.input ?? pkt.items ?? []).forEach((it: any, i: number) => setSlot(i, it));
  void onInv();
});
client.on("inventory_slot", (pkt: any) => {
  if (pkt.window_id !== 0 && pkt.window_id !== "inventory") return;
  setSlot(pkt.slot, pkt.item);
  void onInv();
});

client.on("item_stack_response", (pkt: any) => console.log(`[verify] FULL item_stack_response: ${JSON.stringify(pkt)}`));
client.on("error", (e: any) => console.log(`[verify] error: ${e?.message ?? e}`));
client.on("kick", (r: any) => console.log(`[verify] kicked: ${JSON.stringify(r)}`));
client.on("spawn", () => console.log(`[verify] spawned as ${USERNAME}. In the BDS console run:  give ${USERNAME} oak_log 16`));

const invStr = () => [...world.inventory.entries()].map(([s, i]: any) => `${s}:${i.name}x${i.count}(sid=${i.stackId})`).join(", ") || "(empty)";
const has = (n: string) => [...world.inventory.values()].some((i: any) => i.count > 0 && i.name?.includes(n));
const findItem = (n: string): any => { for (const [slot, i] of world.inventory.entries()) if (i.name?.includes(n) && i.count > 0) return { slot, ...i }; return null; };

// Send a raw item_stack_request and resolve with the server status for its request_id.
function sendRaw(actions: any[], cause: number, label: string): Promise<any> {
  const requestId = nextRequestId();
  return new Promise((resolve) => {
    const handler = (pkt: any) => {
      for (const r of pkt.responses ?? []) {
        if (r.request_id !== requestId) continue;
        client.removeListener("item_stack_response", handler);
        console.log(`[verify] ${label}: status=${r.status} (reqId=${requestId})`);
        resolve(r.status);
      }
    };
    client.on("item_stack_response", handler);
    try { client.queue("item_stack_request", { requests: [{ request_id: requestId, actions, custom_names: [], cause }] }); }
    catch (e: any) { console.log(`[verify] ${label}: queue failed ${e?.message}`); resolve(-100); return; }
    setTimeout(() => { client.removeListener("item_stack_response", handler); resolve(-99); }, 4000);
  });
}

let busy = false, done = false;
async function onInv(): Promise<void> {
  if (busy || done || !registry.isReady() || !has("log")) return;
  busy = true;
  console.log(`[verify] inventory: ${invStr()}`);
  const planks = registry.findByOutputName("planks", true, has);
  if (!planks) { console.log("[verify] FAIL: no planks recipe"); process.exit(1); }

  // EXP A: craft via real craft.ts as-is (log is in slot 0 = the held/selected slot).
  console.log("[verify] === EXP A: craft planks, ingredient in held slot 0 ===");
  const a = await craft(client, world, registry, planks!, {});
  console.log(`[verify] EXP A result: ${JSON.stringify(a)}  | inv: ${invStr()}`);

  if (!a.crafted) {
    // EXP C: plain inventory MOVE oak_log slot0 -> slot9 (no craft). Tests whether
    // ANY item_stack_request inventory op works, and relocates the log off slot 0.
    const lg = findItem("log");
    console.log(`[verify] === EXP C: move oak_log slot ${lg.slot} -> 9 (plain place) ===`);
    const moveActions = [{
      type_id: "place", count: lg.count,
      source: { slot_type: { container_id: "hotbar_and_inventory" }, slot: lg.slot, stack_id: lg.stackId ?? 0 },
      destination: { slot_type: { container_id: "hotbar_and_inventory" }, slot: 9, stack_id: 0 },
    }];
    await sendRaw(moveActions, 0, "EXP C move");
    await new Promise((r) => setTimeout(r, 700));
    console.log(`[verify] inv after move: ${invStr()}`);

    // EXP D: craft again now that the log is (hopefully) in slot 9, not the held slot.
    if (has("log")) {
      console.log("[verify] === EXP D: craft planks, ingredient now off held slot ===");
      const d = await craft(client, world, registry, planks!, {});
      console.log(`[verify] EXP D result: ${JSON.stringify(d)}  | inv: ${invStr()}`);
    } else {
      console.log("[verify] EXP D skipped (no log after move)");
    }
  }

  done = true;
  console.log("[verify] DONE");
  setTimeout(() => process.exit(0), 800);
}

setTimeout(() => { if (!done) { console.log("[verify] TIMEOUT waiting for items/craft"); process.exit(2); } }, 180000);
