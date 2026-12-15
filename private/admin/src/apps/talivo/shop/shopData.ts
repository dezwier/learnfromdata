/** The card shop as the admin sees it (Talivo API: GET /api/v1/admin/shop). */

export type ShopSet = {
  id: number
  sku: string
  level: string
  learning_language: string
  native_language: string
  title: string
  cards: number
  price_cents: number
  shipping_cents: number
  currency: string
  stock: number
  /** Held by checkouts that are still open. */
  reserved: number
  /** What a buyer can take now: 0 while the set (or the shop) is closed. */
  available: number
  is_open: boolean
  ships_within_days: number
  sort_order: number
}

export type OrderStatus = 'pending' | 'paid' | 'shipped' | 'cancelled'

export type OrderItem = { sku: string; title: string; quantity: number }

export type ShopOrder = {
  id: number
  /** The sets in the order, one line each (older API answers: only sku and quantity). */
  items?: OrderItem[]
  /** Its first set, and how many sets it holds in all. */
  sku: string
  quantity: number
  status: OrderStatus
  amount_total_cents: number | null
  currency: string
  email: string | null
  name: string | null
  phone: string | null
  address: string[]
  tracking_url: string | null
  note: string | null
  stripe_payment_intent: string | null
  created_at: string | null
  paid_at: string | null
  shipped_at: string | null
}

export type WaitlistEntry = {
  id: number
  email: string
  wish: string
  created_at: string | null
  notified_at: string | null
}

export type ShopOverview = {
  enabled: boolean
  products: ShopSet[]
  orders: ShopOrder[]
  counts: Record<OrderStatus | 'expired', number>
  waitlist: WaitlistEntry[]
}

export const SHOP_PATH = '/api/v1/admin/shop'

export function money(cents: number | null | undefined, currency = 'eur'): string {
  const value = (cents ?? 0) / 100
  return new Intl.NumberFormat('en-BE', { style: 'currency', currency: currency.toUpperCase() }).format(value)
}

export function when(iso: string | null | undefined): string {
  return iso ? iso.slice(0, 16).replace('T', ' ') : '—'
}

export function stripePaymentUrl(paymentIntent: string | null): string | null {
  return paymentIntent ? `https://dashboard.stripe.com/payments/${paymentIntent}` : null
}

/** "To ship" first: the oldest paid order is the next one to pack. */
export function ordersFor(orders: ShopOrder[], status: OrderStatus | 'all'): ShopOrder[] {
  const list = status === 'all' ? orders : orders.filter((o) => o.status === status)
  if (status !== 'paid') return list
  return [...list].sort((a, b) => (a.paid_at ?? '').localeCompare(b.paid_at ?? ''))
}

export type WaitlistGroup = { wish: string; waiting: WaitlistEntry[]; mailed: number }

/** The waitlist by what people asked for, the longest wait first. */
export function waitlistGroups(entries: WaitlistEntry[]): WaitlistGroup[] {
  const groups = new Map<string, WaitlistGroup>()
  for (const e of entries) {
    const key = e.wish.trim() || 'Any set'
    const g = groups.get(key) ?? { wish: key, waiting: [], mailed: 0 }
    if (e.notified_at) g.mailed += 1
    else g.waiting.push(e)
    groups.set(key, g)
  }
  return [...groups.values()].sort((a, b) => b.waiting.length - a.waiting.length || a.wish.localeCompare(b.wish))
}

/** Euros typed in the admin ("19.99", "19,99") to cents; null when it is not a price. */
export function parseEuros(text: string): number | null {
  const t = text.trim().replace(',', '.')
  if (!/^\d+(\.\d{1,2})?$/.test(t)) return null
  return Math.round(parseFloat(t) * 100)
}

/** What to pack: ``1 × a1.1-it-en, 2 × a1.2-it-en``. */
export function orderLines(o: ShopOrder): string {
  const items = o.items?.length ? o.items : [{ sku: o.sku, title: o.sku, quantity: o.quantity }]
  return items.map((i) => `${i.quantity} × ${i.sku}`).join(', ')
}
