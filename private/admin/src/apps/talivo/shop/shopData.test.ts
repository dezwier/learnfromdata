import { describe, expect, it } from 'vitest'
import { money, orderLines, ordersFor, parseEuros, waitlistGroups, type ShopOrder, type WaitlistEntry } from './shopData'

const order = (id: number, status: ShopOrder['status'], paid_at: string | null): ShopOrder => ({
  id,
  sku: 'a1.1-lt-en',
  quantity: 1,
  status,
  amount_total_cents: 2499,
  currency: 'eur',
  email: null,
  name: null,
  phone: null,
  address: [],
  tracking_url: null,
  note: null,
  stripe_payment_intent: null,
  created_at: null,
  paid_at,
  shipped_at: null,
})

describe('shop admin data', () => {
  it('lists every set of an order', () => {
    expect(orderLines(order(1, 'paid', null))).toBe('1 × a1.1-lt-en')
    const two = {
      ...order(2, 'paid', null),
      quantity: 3,
      items: [
        { sku: 'a1.1-lt-en', title: 'A1.1', quantity: 1 },
        { sku: 'a1.2-lt-en', title: 'A1.2', quantity: 2 },
      ],
    }
    expect(orderLines(two)).toBe('1 × a1.1-lt-en, 2 × a1.2-lt-en')
  })

  it('shows euros', () => {
    expect(money(1999)).toContain('19.99')
  })

  it('reads prices typed either way', () => {
    expect(parseEuros('19.99')).toBe(1999)
    expect(parseEuros('19,9')).toBe(1990)
    expect(parseEuros('5')).toBe(500)
    expect(parseEuros('abc')).toBeNull()
    expect(parseEuros('1.999')).toBeNull()
  })

  it('lists the oldest paid order first to pack', () => {
    const orders = [order(1, 'paid', '2026-12-10'), order(2, 'shipped', '2026-12-01'), order(3, 'paid', '2026-12-02')]
    expect(ordersFor(orders, 'paid').map((o) => o.id)).toEqual([3, 1])
    expect(ordersFor(orders, 'all').map((o) => o.id)).toEqual([1, 2, 3])
  })

  it('groups the waitlist by wish, biggest first', () => {
    const e = (id: number, wish: string, notified_at: string | null = null): WaitlistEntry => ({
      id,
      email: `${id}@x.be`,
      wish,
      created_at: null,
      notified_at,
    })
    const groups = waitlistGroups([e(1, 'Lithuanian'), e(2, ''), e(3, 'Lithuanian'), e(4, 'Lithuanian', '2026-12-01')])
    expect(groups.map((g) => [g.wish, g.waiting.length, g.mailed])).toEqual([
      ['Lithuanian', 2, 1],
      ['Any set', 1, 0],
    ])
  })
})
