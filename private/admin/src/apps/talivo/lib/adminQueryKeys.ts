/** Central query keys for admin API caches and invalidation. */

export const adminQueryKeys = {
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

  courseOverview: () => ['admin', 'course', 'overview'] as const,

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

  conceptTopics: () => ['admin', 'topics'] as const,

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
