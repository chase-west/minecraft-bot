import type { BedrockClient } from "../connection/client.js";
import type { World } from "../world/world.js";
import type { RecipeRegistry, RecipeEntry } from "./registry.js";
import { nextRequestId } from "./request_id.js";
import { safeQueue } from "../connection/version.js";
import { makeLogger } from "../utils/logger.js";

const log = makeLogger("craft");

// Container ids used by the vanilla recipe-book auto-craft (captured from a real
// 1.26 client via a MITM relay). Consume reads from the combined player
// inventory; the result is taken from the virtual creative_output slot.
const CONTAINER_HOTBAR_AND_INVENTORY = "hotbar_and_inventory"; // ContainerSlotType 12
const CONTAINER_CREATIVE_OUTPUT = "creative_output";           // ContainerSlotType 60
const CREATED_OUTPUT_SLOT = 50;                                // virtual result slot

/**
 * Pending crafts indexed by request_id so we can resolve promises when the server
 * answers via item_stack_response.
 */
const pending = new Map<number, { resolve: (ok: boolean) => void; recipeId: string }>();

export function attachCraftResponses(client: BedrockClient): void {
  client.on("item_stack_response", (pkt: any) => {
    const responses = pkt.responses ?? [];
    for (const r of responses) {
      const id = r.request_id;
      const entry = pending.get(id);
      if (!entry) continue;
      pending.delete(id);
      const status = r.status ?? r.result;
      const ok = status === "ok" || status === 0 || status === undefined;
      if (!ok) log.warn(`craft rejected (${entry.recipeId}): status=${status}`);
      entry.resolve(ok);
    }
  });
}

interface CraftOptions {
  destHotbarSlot?: number;
  times?: number;
  timeoutMs?: number;
}

/** True when we have no item tracked in `slot` (or it's empty). */
function isSlotEmpty(world: World, slot: number): boolean {
  const item = world.inventory.get(slot);
  return !item || item.count <= 0;
}

/**
 * Pick a destination slot for the crafted output: a currently-empty slot,
 * preferring the hotbar (0-8) so the result is immediately usable. Never reuse a
 * slot we are consuming from this request.
 */
function findFreeSlot(world: World, exclude: Set<number>): number {
  for (let s = 0; s < 9; s++) if (!exclude.has(s) && isSlotEmpty(world, s)) return s;
  for (let s = 9; s < 36; s++) if (!exclude.has(s) && isSlotEmpty(world, s)) return s;
  for (let s = 0; s < 36; s++) if (!exclude.has(s)) return s;
  return 0;
}

interface ConsumeUnit { slot: number; stackId: number; networkId: number; }

/**
 * Expand each recipe ingredient into one-per-unit consume descriptors, drawn from
 * the inventory slots that actually hold the item. Mirrors how the vanilla client
 * consumes (one count=1 action per ingredient unit). Returns a reason when an
 * ingredient can't be fully sourced from the current inventory.
 */
function gatherConsumeUnits(world: World, recipe: RecipeEntry): { units: ConsumeUnit[]; reason?: string } {
  const units: ConsumeUnit[] = [];
  for (const ing of recipe.inputs) {
    if (!ing.name) return { units: [], reason: "bad_ingredient" };
    let need = ing.count ?? 1;
    for (const [slot, item] of world.inventory.entries()) {
      if (need <= 0) break;
      if (!item || item.count <= 0 || !item.name?.includes(ing.name)) continue;
      const take = Math.min(item.count, need);
      for (let k = 0; k < take; k++) {
        units.push({ slot, stackId: item.stackId ?? 0, networkId: item.networkId ?? 0 });
      }
      need -= take;
    }
    if (need > 0) return { units: [], reason: `missing_ingredient:${ing.name}` };
  }
  return { units };
}

/**
 * Craft `recipe` once and wait for the server's item_stack_response.
 *
 * The request mirrors a real 1.26 client's recipe-book auto-craft byte-for-byte
 * (captured via a MITM relay), which is the ONLY shape this server accepts — an
 * earlier hand-built craft_recipe -> consume -> create -> take request was
 * rejected with status 7 (InvalidCraftRequest). The accepted sequence is:
 *   craft_recipe_auto(recipe_network_id, ingredients[])  // one int_id_meta per unit
 *   results_deprecated(result_items[])                    // legacy, server ignores contents
 *   consume * N                                           // one count=1 per unit, from
 *                                                         //   hotbar_and_inventory
 *   place(creative_output[50] -> hotbar_and_inventory)    // NOT take; no create action
 * Slot stack_ids follow Bedrock's rule: the FIRST reference to a slot in a
 * request uses its real server stack_id; later references to the same slot use
 * the (negative) request_id. The created output's stack_id is the request_id.
 * dynamic_container_id is omitted (absent) on every slot_type, as the client does.
 */
async function craftOnce(
  client: BedrockClient,
  world: World,
  recipe: RecipeEntry,
  opts: CraftOptions,
): Promise<{ crafted: boolean; reason?: string }> {
  const requestId = nextRequestId();

  const { units, reason } = gatherConsumeUnits(world, recipe);
  if (reason) return { crafted: false, reason };

  const ingredients = units.map((u) => ({
    type: "int_id_meta",
    network_id: u.networkId,
    metadata: 32767, // wildcard aux value, as the vanilla client sends
    count: 1,
  }));

  // results_deprecated must carry the recipe's OUTPUT descriptor verbatim (this
  // server validates it, including block_runtime_id) — a reconstructed item with
  // block_runtime_id 0 is rejected with status 7. Fall back to a rebuilt item
  // only if the registry didn't capture the raw output.
  const resultItems = (recipe.rawOutputs && recipe.rawOutputs.length > 0)
    ? recipe.rawOutputs
    : [{
        network_id: recipe.outputNetworkId ?? 0,
        count: recipe.outputCount ?? 1,
        metadata: 0,
        block_runtime_id: 0,
        extra: { has_nbt: 0, can_place_on: [], can_destroy: [] },
      }];

  // One consume per ingredient unit, with Bedrock stack_id sequencing.
  const touched = new Set<number>();
  const consumeActions = units.map((u) => {
    const stackId = touched.has(u.slot) ? requestId : u.stackId;
    touched.add(u.slot);
    return {
      type_id: "consume",
      count: 1,
      source: { slot_type: { container_id: CONTAINER_HOTBAR_AND_INVENTORY }, slot: u.slot, stack_id: stackId },
    };
  });

  const destSlot = opts.destHotbarSlot ?? findFreeSlot(world, touched);

  const actions: any[] = [
    { type_id: "craft_recipe_auto", recipe_network_id: recipe.networkId, times_crafted_2: 1, times_crafted: 1, ingredients },
    { type_id: "results_deprecated", result_items: resultItems, times_crafted: 1 },
    ...consumeActions,
    {
      type_id: "place",
      count: recipe.outputCount ?? 1,
      source: { slot_type: { container_id: CONTAINER_CREATIVE_OUTPUT }, slot: CREATED_OUTPUT_SLOT, stack_id: requestId },
      destination: { slot_type: { container_id: CONTAINER_HOTBAR_AND_INVENTORY }, slot: destSlot, stack_id: 0 },
    },
  ];

  log.info(`craft ${recipe.recipeId} (netId=${recipe.networkId} reqId=${requestId}) units=${units.length} dest=${destSlot}`);
  if (process.env.CRAFT_DEBUG) log.info(`craft request actions: ${JSON.stringify(actions)}`);

  const sent = safeQueue(client, "item_stack_request", {
    requests: [{ request_id: requestId, actions, custom_names: [], cause: -1 }],
  }, recipe.recipeId);
  if (!sent) return { crafted: false, reason: "queue_failed" };

  const timeoutMs = opts.timeoutMs ?? 4000;
  return await new Promise<{ crafted: boolean; reason?: string }>((resolve) => {
    const timer = setTimeout(() => {
      pending.delete(requestId);
      resolve({ crafted: false, reason: "timeout" });
    }, timeoutMs);
    pending.set(requestId, {
      recipeId: recipe.recipeId,
      resolve: (ok) => {
        clearTimeout(timer);
        resolve({ crafted: ok, reason: ok ? undefined : "rejected" });
      },
    });
  });
}

/**
 * Craft `recipe` `opts.times` times. The vanilla recipe book sends one request
 * per craft, so we loop single crafts rather than batching, pausing briefly so
 * the server's inventory_slot updates land before the next craft re-sources its
 * ingredients (and their stack_ids).
 */
export async function craft(
  client: BedrockClient,
  world: World,
  _registry: RecipeRegistry,
  recipe: RecipeEntry,
  opts: CraftOptions = {},
): Promise<{ crafted: boolean; reason?: string }> {
  const times = opts.times ?? 1;
  for (let t = 0; t < times; t++) {
    const res = await craftOnce(client, world, recipe, opts);
    if (!res.crafted) return res;
    if (t < times - 1) await new Promise((r) => setTimeout(r, 150));
  }
  return { crafted: true };
}

/** High-level: craft N copies of an output whose name contains `nameSubstr`. */
export async function craftByOutputName(
  client: BedrockClient,
  world: World,
  registry: RecipeRegistry,
  nameSubstr: string,
  count = 1,
  preferNoTable = false,
): Promise<{ crafted: boolean; reason?: string }> {
  if (!registry.isReady()) {
    return { crafted: false, reason: "recipes_not_loaded" };
  }
  // Bias recipe selection toward a variant whose ingredients we actually hold
  // (mirrors findIngredient's name-substring match).
  const canUse = (ingName: string): boolean => {
    for (const item of world.inventory.values()) {
      if (item.count > 0 && item.name?.includes(ingName)) return true;
    }
    return false;
  };
  const recipe = registry.findByOutputName(nameSubstr, preferNoTable, canUse);
  if (!recipe) {
    return { crafted: false, reason: `no_recipe:${nameSubstr}` };
  }
  return craft(client, world, registry, recipe, { times: count });
}
