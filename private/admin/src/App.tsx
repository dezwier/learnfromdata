import { useEffect, useId, useLayoutEffect, useState } from 'react'
import './App.css'
import { appFor, sectionsFor } from './apps'
import { FilterSidebar } from './components/FilterSidebar'
import { TabIcon } from './components/TabIcon'
import { ViewNav } from './components/ViewNav'
import { GATEWAY, tellPage } from './lib/gateway'
import { CURRENT, pathFor, routeFromPathname } from './lib/route'
import {
  applyTheme,
  getThemePreference,
  setThemePreference,
  type ThemePreference,
} from './lib/theme'
import { VIEW_ALIASES, type Section, type View } from './sections'

const rememberKey = (section: string) => `lfd-admin-view:${CURRENT.slug}:${section}`

/** The view last open in a tab (kept per app in this browser), else its first. */
function remembered(section: Section): string {
  try {
    const id = localStorage.getItem(rememberKey(section.id))
    if (id && section.views.some((v) => v.id === id)) return id
  } catch {
    // Private mode: start at the first view.
  }
  return section.views[0].id
}

/** One view, with its tab's list of views in a sidebar (its own, or one the shell adds). */
function ViewFrame({ section, view, onPick }: { section: Section; view: View; onPick: (id: string) => void }) {
  const Component = view.component
  const nav =
    section.views.length > 1 ? (
      <ViewNav label={section.label} views={section.views} current={view.id} onPick={onPick} />
    ) : undefined
  if (view.ownSidebar) return <Component nav={nav} />
  if (!nav) return <Component />
  return (
    <div className="analytics learn-layout">
      <FilterSidebar nav={nav} />
      <div className="learn-charts-main">
        <Component />
      </div>
    </div>
  )
}

/** One app's admin: four tabs (sections.ts), each a list of views in its sidebar. The address
 * names the view; a tab opens on the view last open in it. */
function App() {
  const app = appFor(CURRENT.slug)
  const sections = app ? sectionsFor(app) : []
  const sectionOf = (id: string) => sections.find((s) => s.views.some((v) => v.id === id))
  const pick = (asked: string): string => {
    const id = VIEW_ALIASES[asked] ?? asked
    if (sectionOf(id)) return id
    const section = sections.find((s) => s.id === id) ?? sections[0]
    return section ? remembered(section) : ''
  }

  const [view, setView] = useState(() => pick(CURRENT.page))
  const [visited, setVisited] = useState<Record<string, boolean>>(() => ({ [pick(CURRENT.page)]: true }))
  const current = sectionOf(view)

  function show(next: string) {
    setView(next)
    setVisited((v) => ({ ...v, [next]: true }))
    const section = sectionOf(next)
    if (section) {
      try {
        localStorage.setItem(rememberKey(section.id), next)
      } catch {
        // Private mode: not remembered.
      }
    }
    tellPage(next)
  }

  function go(next: string) {
    show(next)
    const path = pathFor(CURRENT.slug, next)
    if (window.location.pathname !== path) window.history.pushState(null, '', path)
  }

  useEffect(() => {
    function onPopState() {
      show(pick(routeFromPathname(window.location.pathname).page))
    }
    window.addEventListener('popstate', onPopState)
    return () => window.removeEventListener('popstate', onPopState)
  })

  const [themePref, setThemePref] = useState<ThemePreference>(() => getThemePreference())
  useLayoutEffect(() => {
    // Behind the gateway the site's page sets the theme (see lib/gateway.ts).
    if (!GATEWAY) applyTheme(themePref)
  }, [themePref])
  const themeSwitchId = useId()

  if (!app) {
    return (
      <main className="main">
        <section className="panel">
          <h2>No admin here yet</h2>
          <p className="muted">
            {CURRENT.slug ? `"${CURRENT.slug}" isn't set up in the admin.` : 'Open /admin/<app>/app/.'} See
            learnfromdata shared/admin/SPEC.md, "Adding an app".
          </p>
        </section>
      </main>
    )
  }

  return (
    <div className="app app--authenticated">
      <header className="app-chrome">
        {!GATEWAY && <h1 className="app-chrome-title">{app.name}</h1>}
        <nav className="app-nav tabs" aria-label="Sections">
          {sections.map((s) => (
            <button
              key={s.id}
              type="button"
              className={current?.id === s.id ? 'tab active' : 'tab'}
              aria-current={current?.id === s.id ? 'page' : undefined}
              onClick={() => go(current?.id === s.id ? view : remembered(s))}
            >
              <TabIcon id={s.id} />
              <span className="tab-label">{s.label}</span>
            </button>
          ))}
        </nav>
        {/* Behind the gateway, the site's top bar has the theme toggle. */}
        {!GATEWAY && (
          <div className="top-bar-end">
            <div className="theme-toggle-wrap">
              <span className="theme-toggle-label" id={`${themeSwitchId}-label`}>
                Dark
              </span>
              <button
                type="button"
                id={themeSwitchId}
                role="switch"
                aria-checked={themePref === 'dark'}
                aria-labelledby={`${themeSwitchId}-label`}
                className="theme-toggle"
                onClick={() => {
                  const next: ThemePreference = themePref === 'dark' ? 'light' : 'dark'
                  setThemePref(next)
                  setThemePreference(next)
                }}
              >
                <span className="theme-toggle-knob" aria-hidden />
              </button>
            </div>
          </div>
        )}
      </header>
      <main className="main main--with-bottom-nav">
        {sections.flatMap((s) =>
          s.views.map(
            (v) =>
              visited[v.id] && (
                <div key={v.id} className="tab-panel" hidden={view !== v.id}>
                  <ViewFrame section={s} view={v} onPick={go} />
                </div>
              ),
          ),
        )}
      </main>
    </div>
  )
}

export default App
