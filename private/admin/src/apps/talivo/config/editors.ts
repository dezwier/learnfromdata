import type { ConfigEditor } from '../../../shared/configData'
import { ExerciseFlowsEditor } from './ExerciseFlowsEditor'
import { LanguagesEditor } from './LanguagesEditor'
import { CefrMilestonesEditor, XpRewardsEditor } from './ProgressEditors'

/** Talivo's own editors on the shared Config page; every other setting gets a field by type. */
export const talivoConfigEditors: Record<string, ConfigEditor> = {
  enabled_language_codes: { component: LanguagesEditor, wide: true },
  xp_rewards: { component: XpRewardsEditor, wide: true },
  cefr_milestones: { component: CefrMilestonesEditor, wide: true },
  exercise_flows: { component: ExerciseFlowsEditor, wide: true },
}
