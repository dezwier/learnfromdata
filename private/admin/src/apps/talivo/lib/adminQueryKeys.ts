/** Central query keys for admin API caches and invalidation. */

export const adminQueryKeys = {
  conceptsOverTime: (from: string, to: string, scope: string, entryKindsSorted: string) =>
    ['admin', 'analytics', 'concepts-over-time', from, to, scope, entryKindsSorted] as const,

  lemmasByLanguage: (scope: string) => ['admin', 'analytics', 'lemmas-by-language', scope] as const,

  entryKindDistribution: (from: string, to: string, scope: string, entryKindsSorted: string) =>
    ['admin', 'analytics', 'entry-kind-distribution', from, to, scope, entryKindsSorted] as const,

  userDimensions: () => ['admin', 'analytics', 'user-dimensions'] as const,

  usersOverTime: (from: string, to: string, nativeSorted: string, learningSorted: string) =>
    ['admin', 'analytics', 'users-over-time', from, to, nativeSorted, learningSorted] as const,

  userList: (
    from: string,
    to: string,
    skip: number,
    limit: number,
    nativeSorted: string,
    learningSorted: string,
    search: string,
    sortBy: string,
    sortDir: string,
  ) =>
    [
      'admin',
      'users',
      'list',
      from,
      to,
      skip,
      limit,
      nativeSorted,
      learningSorted,
      search,
      sortBy,
      sortDir,
    ] as const,

  exerciseDimensions: () => ['admin', 'analytics', 'exercise-dimensions'] as const,

  exercisesOverTime: (from: string, to: string, typesSorted: string, langsSorted: string) =>
    ['admin', 'analytics', 'exercises-over-time', from, to, typesSorted, langsSorted] as const,

  exercisesByHour: (
    from: string,
    to: string,
    breakdown: string,
    granularity: string,
    typesSorted: string,
    langsSorted: string,
  ) =>
    [
      'admin',
      'analytics',
      'exercises-by-hour',
      from,
      to,
      breakdown,
      granularity,
      typesSorted,
      langsSorted,
    ] as const,

  languageFeatureLemmaDimensions: () =>
    ['admin', 'analytics', 'language-feature-lemma-dimensions'] as const,

  languageFeatureLemmaCounts: (
    langsSorted: string,
    primaryOnly: boolean,
    cefr: string,
    category: string,
    modelSorted: string,
  ) =>
    [
      'admin',
      'analytics',
      'language-feature-lemma-counts',
      langsSorted,
      String(primaryOnly),
      cefr,
      category,
      modelSorted,
    ] as const,

  languageFeatureReadStats: (lang: string, cefr: string, category: string, modelSorted: string) =>
    [
      'admin',
      'analytics',
      'language-feature-read-stats',
      lang,
      cefr,
      category,
      modelSorted,
    ] as const,

  grammarPairOverview: (
    cefrSorted: string,
    nativeSorted: string,
    learningSorted: string,
    modelSorted: string,
  ) =>
    ['admin', 'analytics', 'grammar-pair-overview', cefrSorted, nativeSorted, learningSorted, modelSorted] as const,

  reportDimensions: () => ['admin', 'content-reports', 'dimensions'] as const,

  reportOverTime: (
    from: string,
    to: string,
    statusSorted: string,
    reasonSorted: string,
    priorityMin: string,
    priorityMax: string,
    reportTargetTypeSorted: string,
  ) =>
    [
      'admin',
      'content-reports',
      'over-time',
      from,
      to,
      statusSorted,
      reasonSorted,
      priorityMin,
      priorityMax,
      reportTargetTypeSorted,
    ] as const,

  conceptDimensions: () => ['admin', 'concepts', 'dimensions'] as const,

  conceptTopics: () => ['admin', 'topics'] as const,

  conceptList: (
    from: string,
    to: string,
    skip: number,
    limit: number,
    entryKindsSorted: string,
    cefrSorted: string,
    wordTypesSorted: string,
    langsSorted: string,
    userId: string,
    termContains: string,
    descriptionContains: string,
    topicsSorted: string,
    hasImageSorted: string,
    topicVisibilitySorted: string,
    sortBy: string,
    sortDir: string,
  ) =>
    [
      'admin',
      'concepts',
      'list',
      from,
      to,
      skip,
      limit,
      entryKindsSorted,
      cefrSorted,
      wordTypesSorted,
      langsSorted,
      userId,
      termContains,
      descriptionContains,
      topicsSorted,
      hasImageSorted,
      topicVisibilitySorted,
      sortBy,
      sortDir,
    ] as const,

  cronRun: (runId: string) => ['admin', 'cron-runs', runId] as const,

  cronRuns: () => ['admin', 'cron-runs'] as const,

  platformConfig: () => ['admin', 'platform-config'] as const,

  ops: () => ['admin', 'ops'] as const,

  opsCronHistory: () => ['admin', 'ops', 'cron-history'] as const,

  languagesCatalog: () => ['admin', 'languages-catalog'] as const,

  reportList: (
    from: string,
    to: string,
    skip: number,
    limit: number,
    statusSorted: string,
    reasonSorted: string,
    priorityMin: string,
    priorityMax: string,
    reportTargetTypeSorted: string,
  ) =>
    [
      'admin',
      'content-reports',
      'list',
      from,
      to,
      skip,
      limit,
      statusSorted,
      reasonSorted,
      priorityMin,
      priorityMax,
      reportTargetTypeSorted,
    ] as const,
}
