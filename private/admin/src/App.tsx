import { useEffect, useId, useLayoutEffect, useState } from 'react'
import './App.css'
import { appFor, pagesFor } from './apps'
import { TabIcon } from './components/TabIcon'
import { GATEWAY, tellPage } from './lib/gateway'
import { CURRENT, pathFor, routeFromPathname } from './lib/route'
import {
  applyTheme,
  getThemePreference,
  setThemePreference,
  type ThemePreference,
} from './lib/theme'

/** One app's admin: the shared pages (Users, Ops), then the app's own, as tabs. */
function App() {
  const app = appFor(CURRENT.slug)
  const pages = app ? pagesFor(app) : []
  const pick = (asked: string) => {
    const id = app?.pageAliases?.[asked] ?? asked
    return pages.some((p) => p.id === id) ? id : (pages[0]?.id ?? '')
  }

  const [page, setPage] = useState(() => pick(CURRENT.page))
  const [visited, setVisited] = useState<Record<string, boolean>>(() => ({ [pick(CURRENT.page)]: true }))

  function go(next: string) {
    setPage(next)
    setVisited((v) => ({ ...v, [next]: true }))
    const path = pathFor(CURRENT.slug, next)
    if (window.location.pathname !== path) window.history.pushState(null, '', path)
    tellPage(next)
  }

  useEffect(() => {
    function onPopState() {
      const next = pick(routeFromPathname(window.location.pathname).page)
      setPage(next)
      setVisited((v) => ({ ...v, [next]: true }))
      tellPage(next)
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
          {pages.map((p) => (
            <button
              key={p.id}
              type="button"
              className={page === p.id ? 'tab active' : 'tab'}
              aria-current={page === p.id ? 'page' : undefined}
              onClick={() => go(p.id)}
            >
              <TabIcon id={p.id} />
              <span className="tab-label">{p.label}</span>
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
        {pages.map(
          ({ id, component: Page }) =>
            visited[id] && (
              <div key={id} className="tab-panel" hidden={page !== id}>
                <Page />
              </div>
            ),
        )}
      </main>
    </div>
  )
}

export default App
