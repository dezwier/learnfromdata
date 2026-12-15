import type { ReactNode } from "react";
import { MultiSelectDropdown } from "../../../components/MultiSelectDropdown";
import type { GuidesAnalyticsState } from "./hooks/useGuidesAnalytics";

/** The Guides filters, shared by Config → Guides and Analytics → Reading. */
export function GuidesFilters({ a, children }: { a: GuidesAnalyticsState; children?: ReactNode }) {
  const overviewLoading = a.overviewQuery.isPending;
  return (
    <div className="learn-filters-stack">
      {children}
      <label className="cards-filter-check">
        <input
          type="checkbox"
          checked={a.usersOnly}
          onChange={(e) => a.setUsersOnly(e.target.checked)}
        />
        Only pairs with users
      </label>
      <MultiSelectDropdown
        title="CEFR"
        loading={overviewLoading}
        emptyText="No levels"
        allSummary="All CEFR"
        options={a.languageFeatureCefrLevels.map((level) => ({
          value: level,
          label: level,
        }))}
        selected={a.selectedCefr}
        onChange={a.setSelectedCefr}
      />
      <MultiSelectDropdown
        title="Native language"
        loading={overviewLoading}
        emptyText="No languages"
        allSummary="All native"
        options={a.nativeLanguages.map((lang) => ({
          value: lang.language_code,
          label: `${lang.language_name} (${lang.language_code})`,
        }))}
        selected={a.selectedNative}
        onChange={a.setSelectedNative}
      />
      <MultiSelectDropdown
        title="Learning language"
        loading={overviewLoading}
        emptyText="No languages"
        allSummary="All learning"
        options={a.learningLanguages.map((lang) => ({
          value: lang.language_code,
          label: `${lang.language_name} (${lang.language_code})`,
        }))}
        selected={a.selectedLearning}
        onChange={a.setSelectedLearning}
      />
      <MultiSelectDropdown
        title="Model"
        loading={overviewLoading}
        emptyText="No models"
        allSummary="Latest"
        options={a.catalogModels.map((model) => ({
          value: model,
          label: model,
        }))}
        selected={a.selectedModels}
        onChange={a.setSelectedModels}
      />
      <label className="learn-filter-field learn-filter-select-label">
        <span className="learn-filter-select-title">Category</span>
        <select
          value={a.languageFeatureCategory}
          onChange={(e) => a.setLanguageFeatureCategory(e.target.value)}
          disabled={a.languageFeatureDimLoading}
        >
          <option value="">All</option>
          {a.languageFeatureCategories.map((cat) => (
            <option key={cat} value={cat}>
              {cat}
            </option>
          ))}
        </select>
      </label>
      <fieldset className="learn-filter-field learn-grammar-sort-fieldset">
        <legend className="learn-filter-select-title">Sort bars by</legend>
        <div className="learn-grammar-sort-radios">
          <label className="learn-grammar-primary-label">
            <input
              type="radio"
              name="guides-x-sort"
              checked={a.languageFeatureXSort === "cefr"}
              onChange={() => a.setLanguageFeatureXSort("cefr")}
            />
            CEFR
          </label>
          <label className="learn-grammar-primary-label">
            <input
              type="radio"
              name="guides-x-sort"
              checked={a.languageFeatureXSort === "category"}
              onChange={() => a.setLanguageFeatureXSort("category")}
            />
            Category
          </label>
          <label className="learn-grammar-primary-label">
            <input
              type="radio"
              name="guides-x-sort"
              checked={a.languageFeatureXSort === "count"}
              onChange={() => a.setLanguageFeatureXSort("count")}
            />
            Count (high → low)
          </label>
        </div>
      </fieldset>
    </div>
  );
}
