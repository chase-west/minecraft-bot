import type { BedrockClient } from "../connection/client.js";
import type { World } from "../world/world.js";
import { makeLogger } from "../utils/logger.js";

const log = makeLogger("recipes");

export interface RecipeEntry {
  recipeId: string;          // e.g. "minecraft:oak_planks"
  networkId: number;         // server-assigned, used in craft_recipe action
  outputName?: string;       // e.g. "oak_planks"
  outputCount?: number;
  outputNetworkId?: number;  // item network_id of the result (for results_deprecated)
  rawOutputs?: any[];        // raw output Item descriptors from crafting_data, sent
                             // verbatim as results_deprecated.result_items (the server
                             // validates these, incl. block_runtime_id)
  inputs: Array<{ name?: string; count?: number; metadata?: number }>;
  width?: number;            // 1..3
  height?: number;           // 1..3
  needsTable: boolean;       // true if pattern won't fit 2x2
}

/**
 * Listens for `crafting_data` packets (sent on join) and builds a recipe table
 * mapping recipe_id and output_name → network_id.
 *
 * The server assigns network_ids per session — they are NOT static. We MUST
 * receive this packet before crafting anything.
 */
export class RecipeRegistry {
  private readonly byRecipeId = new Map<string, RecipeEntry>();
  private readonly byOutput = new Map<string, RecipeEntry[]>();
  private ready = false;

  isReady(): boolean { return this.ready; }
  size(): number { return this.byRecipeId.size; }

  attach(client: BedrockClient, world?: World): void {
    client.on("crafting_data", (pkt: any) => {
      const itemNames = world?.itemNames;
      const recipes = pkt.recipes ?? pkt.crafting_data ?? [];
      for (const r of recipes) {
        try {
          const entry = parseRecipe(r, itemNames);
          if (!entry) continue;
          this.byRecipeId.set(entry.recipeId, entry);
          if (entry.outputName) {
            const arr = this.byOutput.get(entry.outputName) ?? [];
            arr.push(entry);
            this.byOutput.set(entry.outputName, arr);
          }
        } catch (err) {
          log.debug("skipped recipe entry", (err as Error).message);
        }
      }
      this.ready = true;
      log.info(`recipes loaded: ${this.byRecipeId.size}`);
    });
  }

  /** Find the simplest recipe that produces an item whose name contains
   * `nameSubstr`. When `canUse` is given, strongly prefer recipes whose every
   * ingredient the bot can currently supply, so e.g. crafting "planks" picks the
   * oak variant when we hold oak logs rather than an arbitrary wood species. */
  findByOutputName(
    nameSubstr: string,
    preferNoTable = false,
    canUse?: (ingredientName: string) => boolean,
  ): RecipeEntry | null {
    let best: RecipeEntry | null = null;
    let bestScore = -Infinity;
    for (const arr of this.byOutput.values()) {
      for (const r of arr) {
        if (!r.outputName?.includes(nameSubstr)) continue;
        let s = (r.outputCount ?? 1) - r.inputs.length;
        if (preferNoTable && !r.needsTable) s += 100;
        if (canUse && r.inputs.length > 0 && r.inputs.every((ing) => !!ing.name && canUse(ing.name))) {
          s += 1000;
        }
        if (s > bestScore) { bestScore = s; best = r; }
      }
    }
    return best;
  }

  getByRecipeId(id: string): RecipeEntry | null {
    return this.byRecipeId.get(id) ?? null;
  }
}

function parseRecipe(r: any, itemNames?: Map<number, string>): RecipeEntry | null {
  // bedrock-protocol exposes recipes with shape: { type: 'shaped'|'shapeless'|..., recipe: {...} }
  const type = r.type ?? r.recipe_type;
  const data = r.recipe ?? r;
  if (!data) return null;
  const networkId = data.network_id ?? data.recipe_network_id;
  if (typeof networkId !== "number") return null;

  const recipeId = String(data.recipe_id ?? data.identifier ?? data.uuid ?? `unknown_${networkId}`);
  const width = data.width;
  const height = data.height;

  // Outputs. Like inventory items, recipe outputs are ItemStacks carrying only a
  // numeric network_id — no name — so we resolve the name from the itemstates
  // palette, falling back to the recipe_id (usually the output identifier, e.g.
  // "minecraft:oak_planks"). Without this outputName is undefined, the recipe is
  // never indexed by output, and findByOutputName can't find anything to craft.
  const outputs = data.output ?? data.result ?? data.outputs ?? [];
  const firstOut = Array.isArray(outputs) ? outputs[0] : outputs;
  const outputName =
    stripMc(firstOut?.name ?? firstOut?.item_name) ??
    itemNames?.get(firstOut?.network_id) ??
    stripMc(recipeId);
  const outputCount = firstOut?.count ?? firstOut?.stack_size ?? 1;
  const outputNetworkId = firstOut?.network_id;
  const rawOutputs = Array.isArray(outputs) ? outputs : (outputs ? [outputs] : []);

  // Inputs are a GRID: an array of rows, each row an array of ingredient
  // descriptors (shaped recipes) — or a flat array (shapeless). Flatten one
  // level, drop empty cells, and aggregate duplicate ingredients by name (the
  // 3 planks in a pickaxe's top row become {planks, count:3}). Each ingredient
  // is a typed descriptor: int_id_meta carries network_id (resolve via the item
  // palette), string_id_meta carries name. network_ids can be negative.
  const inputArr = data.input ?? data.ingredients ?? data.inputs ?? [];
  const flat = (Array.isArray(inputArr) ? inputArr : [inputArr]).flat();
  const agg = new Map<string, { name: string; count: number; metadata?: number }>();
  for (const i of flat) {
    if (!i || typeof i !== "object" || i.network_id === 0) continue;
    const name = stripMc(i.name ?? i.item_name ?? i.descriptor?.identifier) ?? itemNames?.get(i.network_id);
    if (!name) continue;
    const existing = agg.get(name);
    if (existing) existing.count += i.count ?? 1;
    else agg.set(name, { name, count: i.count ?? 1, metadata: i.metadata });
  }
  const inputs: RecipeEntry["inputs"] = Array.from(agg.values());

  // 2x2 capable when width≤2 AND height≤2 AND type is shapeless OR shaped 2x2
  const needsTable = type === "shaped" ? ((width ?? 0) > 2 || (height ?? 0) > 2) : false;

  return {
    recipeId,
    networkId,
    outputName,
    outputCount,
    outputNetworkId,
    rawOutputs,
    inputs,
    width,
    height,
    needsTable,
  };
}

function stripMc(name?: string): string | undefined {
  if (!name) return undefined;
  return name.startsWith("minecraft:") ? name.slice("minecraft:".length) : name;
}
