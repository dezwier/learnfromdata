import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { apiFetch } from '../../../lib/api'
import { ShopOrders } from './ShopOrders'
import { AddSet, ShopSets } from './ShopSets'
import { SHOP_PATH, waitlistGroups, type ShopOverview, type WaitlistGroup } from './shopData'

/** The card shop on learnfromdata.ai/talivo: sets and stock, orders to pack, the waitlist. */
export function ShopTab() {
  const shop = useQuery({
    queryKey: ['talivo', 'shop'],
    queryFn: () => apiFetch<ShopOverview>(SHOP_PATH),
    refetchInterval: 60_000,
  })
  const data = shop.data
  const refresh = () => void shop.refetch()
  const waiting = data?.waitlist.filter((w) => !w.notified_at).length ?? 0

  return (
    <div className="lfd-page">
      <section className="panel">
        <div className="lfd-head">
          <div>
            <h2>Card shop</h2>
            <p className="muted">
              {data && !data.enabled
                ? 'Stripe is not connected (STRIPE_SECRET_KEY): every set shows sold out.'
                : 'A set can be bought when it is open and has stock. Close it to pause orders.'}{' '}
              <a href="https://learnfromdata.ai/talivo/#shop" target="_blank" rel="noreferrer">
                See the page
              </a>
            </p>
          </div>
          <button type="button" className="btn btn-sm" onClick={refresh}>
            Refresh
          </button>
        </div>
        {shop.error && <p className="error">{shop.error.message}</p>}
        {shop.isLoading && <p className="muted">Loading…</p>}
        {data && (
          <div className="lfd-figures">
            <Figure label="To ship" value={data.counts.paid} hint="paid, not posted" />
            <Figure label="Shipped" value={data.counts.shipped} />
            <Figure label="At checkout" value={data.counts.pending} hint="holding stock" />
            <Figure label="Waitlist" value={waiting} hint="not mailed yet" />
          </div>
        )}
      </section>

      {data && (
        <section className="panel">
          <h2>Sets</h2>
          <ShopSets sets={data.products} onChanged={refresh} />
          <h3 className="lfd-subhead">Add a set</h3>
          <AddSet onAdded={refresh} />
        </section>
      )}

      {data && (
        <section className="panel">
          <h2>Orders</h2>
          <ShopOrders orders={data.orders} onChanged={refresh} />
        </section>
      )}

      {data && (
        <section className="panel">
          <h2>Waitlist</h2>
          <p className="muted">People who asked to hear when a set is back. Copy the addresses, mail them, then mark them mailed.</p>
          {data.waitlist.length === 0 && <p className="muted">Nobody yet.</p>}
          {waitlistGroups(data.waitlist).map((g) => (
            <WaitlistRow key={g.wish} group={g} onChanged={refresh} />
          ))}
        </section>
      )}
    </div>
  )
}

function Figure({ label, value, hint }: { label: string; value: number; hint?: string }) {
  return (
    <div className="lfd-figure">
      <span className="lfd-figure-label">{label}</span>
      <span className="lfd-figure-value">{value}</span>
      {hint && <span className="lfd-figure-hint">{hint}</span>}
    </div>
  )
}

function WaitlistRow({ group, onChanged }: { group: WaitlistGroup; onChanged: () => void }) {
  const [copied, setCopied] = useState(false)
  const [busy, setBusy] = useState(false)
  const emails = group.waiting.map((w) => w.email)

  async function markMailed() {
    if (!window.confirm(`Mark ${emails.length} people waiting for "${group.wish}" as mailed?`)) return
    setBusy(true)
    try {
      await apiFetch(`${SHOP_PATH}/waitlist/notified`, {
        method: 'POST',
        body: JSON.stringify({ ids: group.waiting.map((w) => w.id) }),
      })
      onChanged()
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="shop-wait">
      <div>
        <strong>{group.wish}</strong>
        <span className="muted">
          {' '}
          · {group.waiting.length} waiting{group.mailed ? `, ${group.mailed} mailed` : ''}
        </span>
        {emails.length > 0 && <div className="muted shop-wait-emails">{emails.join(', ')}</div>}
      </div>
      {emails.length > 0 && (
        <div className="lfd-nowrap">
          <button
            type="button"
            className="btn btn-sm"
            onClick={() =>
              void navigator.clipboard.writeText(emails.join(', ')).then(() => {
                setCopied(true)
                setTimeout(() => setCopied(false), 1500)
              })
            }
          >
            {copied ? 'Copied' : 'Copy addresses'}
          </button>{' '}
          <button type="button" className="btn btn-sm" disabled={busy} onClick={() => void markMailed()}>
            Mark mailed
          </button>
        </div>
      )}
    </div>
  )
}
