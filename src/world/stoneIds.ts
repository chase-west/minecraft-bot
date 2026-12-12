/**
 * Known "stone" block runtime IDs — the common sub-surface mining target that
 * drops cobblestone when broken with a pickaxe.
 *
 * The chunk decoder only gives us numeric runtime ids, no names, so we identify
 * stone the same way logIds identifies logs: positively by id, learned at
 * runtime from world geometry (see inferStoneId in semantic.ts).
 *
 * Seeded EMPTY on purpose. Stone runtime ids differ across BDS versions, and
 * the surface "ground" id (grass/dirt/sand) must never be learned as stone —
 * that was the bug this set fixes, where findNearbyStone returned the dominant
 * surface id and the bot mined dirt forever. Stone is only ever learned from a
 * sub-surface scan, so the surface layer can't poison it.
 */
const SEED_STONE_IDS: readonly number[] = [];
const STONE_IDS = new Set<number>(SEED_STONE_IDS);

/** True if the given runtime id is a known stone block. */
export function isStoneId(id: number): boolean {
  return STONE_IDS.has(id);
}

/** Register a runtime id as stone (auto-learned from sub-surface geometry). */
export function addStoneId(id: number): void {
  STONE_IDS.add(id);
}

/** True once at least one stone id has been learned this session. */
export function hasKnownStoneId(): boolean {
  return STONE_IDS.size > 0;
}

/** Drop all learned ids, restoring the seed set. The learned set is
 * process-global, so tests that exercise auto-learning must reset it to stay
 * isolated from each other. Mirrors resetLearnedLogIds. */
export function resetLearnedStoneIds(): void {
  STONE_IDS.clear();
  for (const id of SEED_STONE_IDS) STONE_IDS.add(id);
}
