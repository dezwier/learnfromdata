import { useState } from 'react'
import { apiFetch } from '../../../lib/api'
import { SHOP_PATH, money, orderLines, ordersFor, stripePaymentUrl, when, type OrderStatus, type ShopOrder } from './shopData'

const VIEWS: { id: OrderStatus | 'all'; label: string }[] = [
  { id: 'paid', label: 'To ship' },
  { id: 'shipped', label: 'Shipped' },
  { id: 'pending', label: 'At checkout' },
  { id: 'cancelled', label: 'Cancelled' },
  { id: 'all', label: 'All' },
]

/** Orders, the oldest paid one first: pack it, post it, mark it shipped (the buyer gets a mail). */
export function ShopOrders({ orders, onChanged }: { orders: ShopOrder[]; onChanged: () => void }) {
  const [view, setView] = useState<OrderStatus | 'all'>('paid')
  const list = ordersFor(orders, view)
  return (
    <>
      <div className="lfd-controls">
        <div className="lfd-seg" role="tablist">
          {VIEWS.map((v) => (
            <button key={v.id} type="button" className={view === v.id ? 'active' : ''} onClick={() => setView(v.id)}>
              {v.label}
              {v.id !== 'all' ? ` (${orders.filter((o) => o.status === v.id).length})` : ''}
            </button>
          ))}
        </div>
      </div>
      {list.length === 0 && <p className="muted">{view === 'paid' ? 'Nothing to ship.' : 'No orders here.'}</p>}
      {list.length > 0 && (
        <ul className="lfd-list">
          {list.map((o) => (
            <OrderItem key={o.id} order={o} onChanged={onChanged} />
          ))}
        </ul>
      )}
    </>
  )
}

function OrderItem({ order: o, onChanged }: { order: ShopOrder; onChanged: () => void }) {
  const [tracking, setTracking] = useState(o.tracking_url ?? '')
  const [notify, setNotify] = useState(true)
  const [note, setNote] = useState(o.note ?? '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const stripe = stripePaymentUrl(o.stripe_payment_intent)

  async function post(path: string, body: unknown, method = 'POST') {
    setBusy(true)
    setError(null)
    try {
      await apiFetch(`${SHOP_PATH}/orders/${o.id}/${path}`, { method, body: JSON.stringify(body) })
      onChanged()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not save')
    } finally {
      setBusy(false)
    }
  }

  return (
    <li>
      <div className="lfd-list-top">
        <span>
          <strong>
            #{o.id} · {orderLines(o)}
          </strong>
          <span className="muted"> · {money(o.amount_total_cents, o.currency)}</span>
          <span className={`lfd-badge shop-status shop-status--${o.status}`}>{o.status}</span>
        </span>
        <span className="muted lfd-nowrap">{when(o.paid_at ?? o.created_at)}</span>
      </div>
      {o.status !== 'pending' && (
        <div className="shop-order">
          <address>
            <strong>{o.name ?? '—'}</strong>
            {o.address.map((line) => (
              <span key={line}>{line}</span>
            ))}
          </address>
          <div className="muted">
            {o.email && <a href={`mailto:${o.email}`}>{o.email}</a>}
            {o.phone && <span> · {o.phone}</span>}
            {stripe && (
              <span>
                {' '}
                ·{' '}
                <a href={stripe} target="_blank" rel="noreferrer">
                  Payment in Stripe
                </a>
              </span>
            )}
            {o.shipped_at && <span> · shipped {when(o.shipped_at)}</span>}
            {o.tracking_url && (
              <span>
                {' '}
                ·{' '}
                <a href={o.tracking_url} target="_blank" rel="noreferrer">
                  tracking
                </a>
              </span>
            )}
          </div>
        </div>
      )}
      {o.status === 'paid' && (
        <div className="shop-actions">
          <input
            value={tracking}
            placeholder="Tracking link (optional)"
            onChange={(e) => setTracking(e.target.value)}
          />
          <label className="lfd-check">
            <input type="checkbox" checked={notify} onChange={(e) => setNotify(e.target.checked)} /> Mail the buyer
          </label>
          <button
            type="button"
            className="btn btn-sm primary"
            disabled={busy}
            onClick={() => void post('shipped', { tracking_url: tracking || null, notify })}
          >
            Mark shipped
          </button>
        </div>
      )}
      {(o.status === 'paid' || o.status === 'shipped') && (
        <div className="shop-actions">
          <input
            value={note}
            placeholder="Note"
            onChange={(e) => setNote(e.target.value)}
            onBlur={() => note !== (o.note ?? '') && void post('note', { note }, 'PUT')}
          />
          <button
            type="button"
            className="btn btn-sm btn-danger"
            disabled={busy}
            title="After you refunded it in Stripe"
            onClick={() => {
              if (window.confirm(`Cancel order #${o.id}? Refund it in Stripe first. Its sets go back on the shelf.`)) {
                void post('cancel', { restock: true })
              }
            }}
          >
            Cancel (refunded)
          </button>
        </div>
      )}
      {error && <div className="error">{error}</div>}
    </li>
  )
}
