import { useState } from 'react'
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiFetch } from '../lib/api'
import { adminPath } from './adminApi'
import { PAGE_SIZE, formatCell, shortId, usersQuery, type Sort, type UserItem, type UserList } from './usersData'

/** Users of the app: the list, make admin, delete (lfd-admin). Users over time is on Analytics. */
export function UsersPage() {
  const qc = useQueryClient()
  const [searchInput, setSearchInput] = useState('')
  const [search, setSearch] = useState('')
  const [sort, setSort] = useState<Sort>('created_at')
  const [dir, setDir] = useState<'asc' | 'desc'>('desc')
  const [page, setPage] = useState(0)
  const [filters, setFilters] = useState<Record<string, string>>({})
  const [selected, setSelected] = useState<UserItem | null>(null)

  const list = useQuery({
    queryKey: ['lfd-admin', 'users', search, filters, sort, dir, page],
    queryFn: () => apiFetch<UserList>(adminPath(`users?${usersQuery({ search, sort, dir, page, filters })}`)),
    placeholderData: keepPreviousData,
  })

  const items = list.data?.items ?? []
  const columns = list.data?.columns ?? []
  const total = list.data?.total ?? 0
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE))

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
          {(list.data?.filters ?? []).map((f) => (
            <select
              key={f.label}
              aria-label={f.label}
              value={filters[f.label] ?? ''}
              onChange={(e) => {
                setFilters({ ...filters, [f.label]: e.target.value })
                setPage(0)
              }}
            >
              <option value="">{f.label}: all</option>
              {f.options.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label} ({o.count})
                </option>
              ))}
            </select>
          ))}
        </form>
        {list.error && <p className="error">{list.error.message}</p>}
        {list.isLoading ? (
          <p className="muted">Loading…</p>
        ) : items.length === 0 ? (
          <p className="muted">{search ? `No users match "${search}".` : Object.values(filters).some(Boolean) ? 'No users match these filters.' : 'No users yet.'}</p>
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
