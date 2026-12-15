import { Shell } from '../components/Shell'
import { CURRENT } from '../lib/route'
import { HUB_SECTIONS, hubName } from './hubSections'

/** The public hub: Monitoring and Costs for one app, or for all of them (slug "all"). */
export function HubApp() {
  const name = hubName(CURRENT.slug)
  if (!name) {
    return (
      <main className="main">
        <section className="panel">
          <h2>No such app</h2>
          <p className="muted">Open /hub/all/app/ or /hub/&lt;app&gt;/app/.</p>
        </section>
      </main>
    )
  }
  return <Shell name={name} sections={HUB_SECTIONS} />
}
