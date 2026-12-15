import './App.css'
import { appFor, sectionsFor } from './apps'
import { Shell } from './components/Shell'
import { CURRENT } from './lib/route'

/** One app's admin: its four tabs and their views (apps.tsx), in the shared Shell. */
function App() {
  const app = appFor(CURRENT.slug)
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
  return <Shell name={app.name} sections={sectionsFor(app)} />
}

export default App
