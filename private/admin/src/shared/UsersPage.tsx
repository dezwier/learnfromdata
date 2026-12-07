import { useMemo, useState } from 'react'
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Line } from 'react-chartjs-2'
import { ChartStatus } from '../components/ChartStatus'
import { apiFetch } from '../lib/api'
import { chartTheme } from '../lib/chartTheme'
import { adminPath } from './adminApi'
import { PAGE_SIZE, formatCell, runningTotal, shortId, usersQuery, type Sort, type UserItem, type UserList } from './usersData'

const RANGES = [
  { days: 30, label: '30 days' },
  { days: 90, label: '90 days' },
  { days: 365, label: '1 year' },
] as const

/** Users of the app: sign-ups over time, the list, make admin, delete (lfd-admin). */
export function UsersPage() {
  const qc = useQueryClient()
  const [days, setDays] = useState<number>(30)
  const [cumulative, setCumulative] = useState(true)
  const [searchInput, setSearchInput] = useState('')
  const [search, setSearch] = useState('')
  const [sort, setSort] = useState<Sort>('created_at')
  const [dir, setDir] = useState<'asc' | 'desc'>('desc')
  const [page, setPage] = useState(0)
  const [selected, setSelected] = useState<UserItem | null>(null)

  const overTime = useQuery({
    queryKey: ['lfd-admin', 'users-over-time', days],
    queryFn: () =>
      apiFetch<{ buckets: { date: string; count: number }[]; before: number }>(adminPath(`users/over-time?days=${days}`)),
  })
  const list = useQuery({
    queryKey: ['lfd-admin', 'users', search, sort, dir, page],
    queryFn: () => apiFetch<UserList>(adminPath(`users?${usersQuery({ search, sort, dir, page })}`)),
    placeholderData: keepPreviousData,
  })

  const lineData = useMemo(() => {
    const buckets = overTime.data?.buckets ?? []
    const daily = buckets.map((b) => b.count)
    return {
      labels: buckets.map((b) => b.date),
      datasets: [
        {
          label: cumulative ? 'Users' : 'Sign-ups',
          data: cumulative ? runningTotal(overTime.data?.before ?? 0, daily) : daily,
          borderColor: chartTheme.line.borderColor,
          backgroundColor: chartTheme.line.backgroundColor,
          tension: 0.15,
          fill: true,
          pointRadius: 0,
        },
      ],
    }
  }, [overTime.data, cumulative])

  const items = list.data?.items ?? []
  const columns = list.data?.columns ?? []
  const total = list.data?.total ?? 0
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE))
  const signUps = (overTime.data?.buckets ?? []).reduce((n, b) => n + b.count, 0)
  const rangeLabel = RANGES.find((r) => r.days === days)?.label ?? `${days} days`
  const summary = !overTime.data
    ? 'Users over time (UTC).'
    : cumulative
      ? `${overTime.data.before + signUps} users, ${signUps} joined in the last ${rangeLabel}.`
      : `${signUps} new users in the last ${rangeLabel}, per day (UTC).`

  function sortBy(column: Sort) {
    if (sort === column) setDir(dir === 'asc' ? 'desc' : 'asc')
    else {
      setSort(column)
      setDir(column === 'created_at' ? 'desc' : 'asc')
    }
    setPage(0)
  }
  const arrow = (column: Sort) => (sort === column ? (dir === 'asc' ? ' ↑' : ' ↓') : '')

  return (
    <div className="lfd-page">
      <section className="panel">
        <div className="lfd-head">
          <div>
            <h2>Users over time</h2>
            <p className="muted">{summary}</p>
          </div>
        </div>
        <div className="lfd-controls">
          <div className="lfd-seg" role="group" aria-label="Range">
            {RANGES.map((r) => (
              <button
                key={r.days}
                type="button"
                className={r.days === days ? 'active' : undefined}
                aria-pressed={r.days === days}
                onClick={() => setDays(r.days)}
              >
                {r.label}
              </button>
            ))}
          </div>
          <label className="lfd-check">
            <input type="checkbox" checked={cumulative} onChange={(e) => setCumulative(e.target.checked)} />
            Cumulative
          </label>
        </div>
        <div className="chart-wrap">
          <ChartStatus loading={overTime.isLoading} error={overTime.error?.message}>
            <Line
              data={lineData}
              options={{
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                  x: { grid: { display: false }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 5 } },
                  y: { beginAtZero: !cumulative, grid: { display: false }, ticks: { precision: 0 } },
                },
              }}
            />
          </ChartStatus>
        </div>
      </section>

      <section className="panel">
        <div className="lfd-head">
          <div>
            <h2>Users</h2>
            <p className="muted">{list.data ? `${total} ${total === 1 ? 'user' : 'users'}` : ' '}</p>
          </div>
        </div>
        <form
          className="lfd-search"
          onSubmit={(e) => {
            e.preventDefault()
            setSearch(searchInput)
            setPage(0)
          }}
        >
          <input
            type="search"
            placeholder="Email or name"
            value={searchInput}
            onChange={(e) => setSearchInput(e.target.value)}
            aria-label="Search users"
          />
          <button type="submit" className="btn">
            Search
          </button>
        </form>
        {list.error && <p className="error">{list.error.message}</p>}
        {list.isLoading ? (
          <p className="muted">Loading…</p>
        ) : items.length === 0 ? (
          <p className="muted">{search ? `No users match "${search}".` : 'No users yet.'}</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table lfd-users">
              <thead>
                <tr>
                  <th className="col-hide-mobile">
                    <button type="button" className="th-sort" onClick={() => sortBy('id')}>
                      ID{arrow('id')}
                    </button>
                  </th>
                  <th>
                    <button type="button" className="th-sort" onClick={() => sortBy('email')}>
                      User{arrow('email')}
                    </button>
                  </th>
                  <th className="lfd-right">
                    <button type="button" className="th-sort" onClick={() => sortBy('created_at')}>
                      Joined{arrow('created_at')}
                    </button>
                  </th>
                  {columns.map((c) => (
                    <th key={c} className="col-hide-mobile">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {items.map((u) => (
                  <tr key={u.id} className="lfd-row" onClick={() => setSelected(u)}>
                    <td className="col-hide-mobile lfd-muted-cell" title={String(u.id)}>{shortId(u.id)}</td>
                    <td className="lfd-user">
                      <button type="button" className="lfd-user-name" onClick={() => setSelected(u)}>
                        {u.name ?? u.email ?? `User ${u.id}`}
                      </button>
                      {u.is_admin && <span className="lfd-badge">Admin</span>}
                      {u.is_premium && <span className="lfd-badge lfd-badge--premium">Premium</span>}
                      {u.name && u.email && <span className="lfd-user-email">{u.email}</span>}
                    </td>
                    <td className="lfd-right lfd-nowrap">{u.created_at?.slice(0, 10) ?? '—'}</td>
                    {columns.map((c) => (
                      <td key={c} className="col-hide-mobile">
                        {formatCell(u.columns[c])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {pages > 1 && (
          <div className="pager">
            <button type="button" className="btn" disabled={page === 0} onClick={() => setPage(page - 1)}>
              Previous
            </button>
            <span className="muted">
              Page {page + 1} of {pages}
            </span>
            <button type="button" className="btn" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>
              Next
            </button>
          </div>
        )}
      </section>

      {selected && (
        <UserDialog
          user={selected}
          hasAdmin={list.data?.has_admin !== false}
          onClose={() => setSelected(null)}
          onChanged={() => void qc.invalidateQueries({ queryKey: ['lfd-admin'] })}
        />
      )}
    </div>
  )
}

function UserDialog({
  user,
  hasAdmin,
  onClose,
  onChanged,
}: {
  user: UserItem
  hasAdmin: boolean
  onClose: () => void
  onChanged: () => void
}) {
  const [confirmDelete, setConfirmDelete] = useState('')
  const toggle = useMutation({
    mutationFn: () =>
      apiFetch<UserItem>(adminPath(`users/${user.id}`), {
        method: 'PATCH',
        body: JSON.stringify({ is_admin: !user.is_admin }),
      }),
    onSuccess: () => {
      onChanged()
      onClose()
    },
  })
  const remove = useMutation({
    mutationFn: () => apiFetch<void>(adminPath(`users/${user.id}`), { method: 'DELETE' }),
    onSuccess: () => {
      onChanged()
      onClose()
    },
  })
  const error = toggle.error?.message ?? remove.error?.message
  const label = user.email ?? user.name ?? `user ${user.id}`

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <div className="modal" role="dialog" aria-modal="true" aria-label={label} onClick={(e) => e.stopPropagation()}>
        <h2>{user.name ?? user.email ?? `User ${user.id}`}</h2>
        <dl className="lfd-facts">
          <dt>ID</dt>
          <dd>{user.id}</dd>
          <dt>Email</dt>
          <dd>{user.email ?? '—'}</dd>
          <dt>Joined</dt>
          <dd>{user.created_at?.slice(0, 16).replace('T', ' ') ?? '—'}</dd>
          {hasAdmin && (
            <>
              <dt>Admin</dt>
              <dd>{user.is_admin ? 'Yes' : 'No'}</dd>
            </>
          )}
          {user.is_premium !== null && (
            <>
              <dt>Premium</dt>
              <dd>{user.is_premium ? 'Yes' : 'No'}</dd>
            </>
          )}
          {Object.entries(user.columns).map(([k, v]) => (
            <div key={k} className="lfd-fact">
              <dt>{k}</dt>
              <dd>{formatCell(v)}</dd>
            </div>
          ))}
        </dl>
        {error && <p className="error">{error}</p>}
        <div className="modal-actions">
          {hasAdmin && (
            <button type="button" className="btn" disabled={toggle.isPending} onClick={() => toggle.mutate()}>
              {user.is_admin ? 'Remove admin' : 'Make admin'}
            </button>
          )}
          <button type="button" className="btn" onClick={onClose}>
            Close
          </button>
        </div>
        <div className="lfd-danger">
          <p className="muted">
            Delete this account and all its data, as "Delete account" in the app does. Type the email to confirm.
          </p>
          <input
            type="text"
            value={confirmDelete}
            onChange={(e) => setConfirmDelete(e.target.value)}
            placeholder={user.email ?? String(user.id)}
            aria-label="Type the email to confirm"
          />
          <button
            type="button"
            className="btn btn-danger"
            disabled={remove.isPending || confirmDelete.trim() !== (user.email ?? String(user.id))}
            onClick={() => remove.mutate()}
          >
            Delete account
          </button>
        </div>
      </div>
    </div>
  )
}
