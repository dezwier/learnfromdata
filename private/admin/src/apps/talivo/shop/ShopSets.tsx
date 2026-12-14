import { useState } from 'react'
import { apiFetch } from '../../../lib/api'
import { SHOP_PATH, money, parseEuros, type ShopSet } from './shopData'

type Draft = { stock: string; price: string; shipping: string; days: string; title: string; cards: string }

const draftOf = (s: ShopSet): Draft => ({
  stock: String(s.stock),
  price: (s.price_cents / 100).toFixed(2),
  shipping: (s.shipping_cents / 100).toFixed(2),
  days: String(s.ships_within_days),
  title: s.title,
  cards: String(s.cards),
})

/** The printed sets: stock on the shelf, price, and open or closed (closed reads "sold out"). */
export function ShopSets({ sets, onChanged }: { sets: ShopSet[]; onChanged: () => void }) {
  const [editing, setEditing] = useState<string | null>(null)
  const [draft, setDraft] = useState<Draft | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  async function patch(sku: string, body: Record<string, unknown>) {
    setBusy(true)
    setError(null)
    try {
      await apiFetch(`${SHOP_PATH}/sets/${encodeURIComponent(sku)}`, { method: 'PATCH', body: JSON.stringify(body) })
      onChanged()
      return true
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not save')
      return false
    } finally {
      setBusy(false)
    }
  }

  async function save(s: ShopSet) {
    if (!draft) return
    const price = parseEuros(draft.price)
    const shipping = parseEuros(draft.shipping)
    if (price === null || shipping === null) {
      setError('Prices look like 19.99')
      return
    }
    const ok = await patch(s.sku, {
      stock: Number(draft.stock),
      price_cents: price,
      shipping_cents: shipping,
      ships_within_days: Number(draft.days),
      title: draft.title.trim(),
      cards: Number(draft.cards),
    })
    if (ok) setEditing(null)
  }

  if (sets.length === 0) {
    return <p className="muted">No sets yet. Add one below: it starts closed, without stock, and the page shows it sold out.</p>
  }

  const field = (key: keyof Draft, width = '5rem') => (
    <input
      value={draft?.[key] ?? ''}
      onChange={(e) => setDraft((d) => (d ? { ...d, [key]: e.target.value } : d))}
      style={{ width }}
    />
  )

  return (
    <>
      {error && <p className="error">{error}</p>}
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Set</th>
              <th className="num">Price</th>
              <th className="num">Post</th>
              <th className="num">On shelf</th>
              <th className="num col-hide-mobile">Held</th>
              <th className="num">Can buy</th>
              <th className="num col-hide-mobile">Ships in</th>
              <th>Shop</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {sets.map((s) =>
              editing === s.sku ? (
                <tr key={s.sku}>
                  <td>
                    {field('title', '100%')}
                    <div className="muted">
                      {s.sku} · {field('cards', '4rem')} cards
                    </div>
                  </td>
                  <td className="num">€ {field('price')}</td>
                  <td className="num">€ {field('shipping')}</td>
                  <td className="num">{field('stock', '4rem')}</td>
                  <td className="num col-hide-mobile">{s.reserved}</td>
                  <td className="num">{s.available}</td>
                  <td className="num col-hide-mobile">{field('days', '3rem')} days</td>
                  <td>{s.is_open ? 'Open' : 'Closed'}</td>
                  <td className="lfd-nowrap">
                    <button type="button" className="btn btn-sm primary" disabled={busy} onClick={() => void save(s)}>
                      Save
                    </button>{' '}
                    <button type="button" className="btn btn-sm ghost" onClick={() => setEditing(null)}>
                      Cancel
                    </button>
                  </td>
                </tr>
              ) : (
                <tr key={s.sku}>
                  <td>
                    {s.title}
                    <div className="muted">
                      {s.sku} · {s.cards} cards
                    </div>
                  </td>
                  <td className="num">{money(s.price_cents, s.currency)}</td>
                  <td className="num">{money(s.shipping_cents, s.currency)}</td>
                  <td className={`num ${s.stock < 0 ? 'error' : ''}`}>{s.stock}</td>
                  <td className="num col-hide-mobile">{s.reserved}</td>
                  <td className="num">{s.available}</td>
                  <td className="num col-hide-mobile">{s.ships_within_days} days</td>
                  <td>
                    <label className="lfd-check">
                      <input
                        type="checkbox"
                        checked={s.is_open}
                        disabled={busy}
                        onChange={(e) => void patch(s.sku, { is_open: e.target.checked })}
                      />
                      {s.is_open ? 'Open' : 'Closed'}
                    </label>
                  </td>
                  <td>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => {
                        setEditing(s.sku)
                        setDraft(draftOf(s))
                      }}
                    >
                      Edit
                    </button>
                  </td>
                </tr>
              ),
            )}
          </tbody>
        </table>
      </div>
    </>
  )
}

/** A new set: level and language pair; it starts closed, without stock. */
export function AddSet({ onAdded }: { onAdded: () => void }) {
  const [level, setLevel] = useState('A1.1')
  const [learning, setLearning] = useState('')
  const [native, setNative] = useState('en')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  async function add() {
    setBusy(true)
    setError(null)
    try {
      await apiFetch(`${SHOP_PATH}/sets`, {
        method: 'POST',
        body: JSON.stringify({ level, learning_language: learning, native_language: native }),
      })
      setLearning('')
      onAdded()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not add')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="shop-add">
      <label>
        Level <input value={level} onChange={(e) => setLevel(e.target.value)} style={{ width: '5rem' }} />
      </label>
      <label>
        Learns <input value={learning} placeholder="lt" onChange={(e) => setLearning(e.target.value)} style={{ width: '4rem' }} />
      </label>
      <label>
        Speaks <input value={native} placeholder="en" onChange={(e) => setNative(e.target.value)} style={{ width: '4rem' }} />
      </label>
      <button type="button" className="btn btn-sm" disabled={busy || !learning || !native} onClick={() => void add()}>
        Add set
      </button>
      {error && <span className="error">{error}</span>}
    </div>
  )
}
