import { describe, expect, it } from 'vitest'
import { routeFromPathname, pathFor } from './route'

describe('routeFromPathname', () => {
  it('reads the app and page', () => {
    expect(routeFromPathname('/admin/talivo/app/ops')).toEqual({ prefix: 'admin', slug: 'talivo', page: 'ops' })
  })
  it('defaults to the first page', () => {
    expect(routeFromPathname('/admin/talivo/app/')).toEqual({ prefix: 'admin', slug: 'talivo', page: '' })
    expect(routeFromPathname('/admin/encyclopia/app')).toEqual({ prefix: 'admin', slug: 'encyclopia', page: '' })
  })
  it('reads the public hub', () => {
    expect(routeFromPathname('/hub/all/app/hosting')).toEqual({ prefix: 'hub', slug: 'all', page: 'hosting' })
  })
  it('has no app outside /admin/<app>/app', () => {
    expect(routeFromPathname('/')).toEqual({ prefix: 'admin', slug: '', page: '' })
    expect(routeFromPathname('/admin/_app/index.html')).toEqual({ prefix: 'admin', slug: '', page: '' })
  })
})

describe('pathFor', () => {
  it('builds page paths', () => {
    expect(pathFor('talivo', 'users')).toBe('/admin/talivo/app/users')
    expect(pathFor('talivo', '')).toBe('/admin/talivo/app/')
    expect(pathFor('all', 'status', 'hub')).toBe('/hub/all/app/status')
  })
})
