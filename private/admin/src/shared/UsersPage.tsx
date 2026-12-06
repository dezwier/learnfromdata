import { useMemo, useState } from 'react'
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Line } from 'react-chartjs-2'
import { ChartStatus } from '../components/ChartStatus'
import { apiFetch } from '../lib/api'
import { chartTheme } from '../lib/chartTheme'
import { adminPath } from './adminApi'
import { PAGE_SIZE, formatCell, usersQuery, type Sort, type UserItem, type UserList } from './usersData'

const RANGES = [30, 90, 365] as const

/** Users of the app: sign-ups over time, the list, make admin, delete (lfd-admin). */
export function UsersPage() {
  const qc = useQueryClient()
  const [days, setDays] = useState<(typeof RANGES)[number]>(30)
  const [searchInput, setSearchInput] = useState('')
  const [search, setSearch] = useState('')
  const [sort, setSort] = useState<Sort>('created_at')
  const [dir, setDir] = useState<'asc' | 'desc'>('desc')
  const [page, setPage] = useState(0)
  const [selected, setSelected] = useState<UserItem | null>(null)

  const overTime = useQuery({
    queryKey: ['lfd-admin', 'users-over-time', days],
    queryFn: () => apiFetch<{ buckets: { date: string; count: number }[] }>(adminPath(`users/over-time?days=${days}`)),
  })
  const list = useQuery({
    queryKey: ['lfd-admin', 'users', search, sort, dir, page],
    queryFn: () => apiFetch<UserList>(adminPath(`users?${usersQuery({ search, sort, dir, page })}`)),
    placeholderData: keepPreviousData,
  })

  const lineData = useMemo(() => {
    const buckets = overTime.data?.buckets ?? []
    return {
      labels: buckets.map((b) => b.date),
      datasets: [
        {
          label: 'Sign-ups per day',
          data: buckets.map((b) => b.count),
          borderColor: chartTheme.line.borderColor,
          backgroundColor: chartTheme.line.backgroundColor,
          tension: 0.15,
          fill: true,
          pointRadius: 0,
        },
      ],
    }
  }, [overTime.data])

  const items = list.data?.items ?? []
  const columns = list.data?.columns ?? []
  const total = list.data?.total ?? 0
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE))
  const hasPremium = items.some((u) => u.is_premium !== null)
  const signUps = (overTime.data?.buckets ?? []).reduce((n, b) => n + b.count, 0)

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
        <div className="chart-panel-header">
          <div className="chart-panel-header-text">
            <h2>Sign-ups</h2>
            <p className="muted">
              {overTime.data ? `${signUps} new users in the last ${days} days (UTC).` : 'New users per day (UTC).'}
            </p>
          </div>
          <div className="seg" role="group" aria-label="Range">
            {RANGES.map((r) => (
              <button key={r} type="button" className={r === days ? 'btn active' : 'btn'} onClick={() => setDays(r)}>
                {r} days
              </button>
            ))}
          </div>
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
                  x: { grid: { display: false } },
                  y: { beginAtZero: true, grid: { display: false }, ticks: { precision: 0 } },
                },
              }}
            />
          </ChartStatus>
        </div>
      </section>

      <section className="panel">
        <div className="chart-panel-header">
          <div className="chart-panel-header-text">
            <h2>Users</h2>
            <p className="muted">{list.data ? `${total} ${total === 1 ? 'user' : 'users'}` : ' '}</p>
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
        </div>
        {list.error && <p className="error">{list.error.message}</p>}
        {list.isLoading ? (
          <p className="muted">Loading…</p>
        ) : items.length === 0 ? (
          <p className="muted">{search ? `No users match "${search}".` : 'No users yet.'}</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th className="col-id col-sticky">
                    <button type="button" className="th-sort" onClick={() => sortBy('id')}>
                      ID{arrow('id')}
                    </button>
                  </th>
                  <th>Name</th>
                  <th>
                    <button type="button" className="th-sort" onClick={() => sortBy('email')}>
                      Email{arrow('email')}
                    </button>
                  </th>
                  <th className="col-created">
                    <button type="button" className="th-sort" onClick={() => sortBy('created_at')}>
                      Joined{arrow('created_at')}
                    </button>
                  </th>
                  <th>Admin</th>
                  {hasPremium && <th>Premium</th>}
                  {columns.map((c) => (
                    <th key={c} className="col-hide-mobile">
                      {c}
                    </th>
                  ))}
                  <th className="col-actions" aria-label="Actions" />
                </tr>
              </thead>
              <tbody>
                {items.map((u) => (
                  <tr key={u.id}>
                    <td className="col-id col-sticky">{u.id}</td>
                    <td>{u.name ?? '—'}</td>
                    <td>{u.email ?? '—'}</td>
                    <td className="col-created">{u.created_at?.slice(0, 10) ?? '—'}</td>
                    <td>{u.is_admin ? 'Yes' : ''}</td>
                    {hasPremium && <td>{u.is_premium ? 'Yes' : ''}</td>}
                    {columns.map((c) => (
                      <td key={c} className="col-hide-mobile">
                        {formatCell(u.columns[c])}
                      </td>
                    ))}
                    <td className="col-actions">
                      <button type="button" className="btn-sm" onClick={() => setSelected(u)}>
                        Open
                      </button>
                    </td>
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
          onClose={() => setSelected(null)}
          onChanged={() => void qc.invalidateQueries({ queryKey: ['lfd-admin'] })}
        />
      )}
    </div>
  )
}

function UserDialog({ user, onClose, onChanged }: { user: UserItem; onClose: () => void; onChanged: () => void }) {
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
          <dt>Admin</dt>
          <dd>{user.is_admin ? 'Yes' : 'No'}</dd>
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
          <button type="button" className="btn" disabled={toggle.isPending} onClick={() => toggle.mutate()}>
            {user.is_admin ? 'Remove admin' : 'Make admin'}
          </button>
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
