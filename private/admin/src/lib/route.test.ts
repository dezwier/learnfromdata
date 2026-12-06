import { describe, expect, it } from 'vitest'
import { routeFromPathname, pathFor } from './route'

describe('routeFromPathname', () => {
  it('reads the app and page', () => {
    expect(routeFromPathname('/admin/talivo/app/ops')).toEqual({ slug: 'talivo', page: 'ops' })
  })
  it('defaults to the first page', () => {
    expect(routeFromPathname('/admin/talivo/app/')).toEqual({ slug: 'talivo', page: '' })
    expect(routeFromPathname('/admin/encyclopia/app')).toEqual({ slug: 'encyclopia', page: '' })
  })
  it('has no app outside /admin/<app>/app', () => {
    expect(routeFromPathname('/')).toEqual({ slug: '', page: '' })
    expect(routeFromPathname('/admin/_app/index.html')).toEqual({ slug: '', page: '' })
  })
})

describe('pathFor', () => {
  it('builds page paths', () => {
    expect(pathFor('talivo', 'users')).toBe('/admin/talivo/app/users')
    expect(pathFor('talivo', '')).toBe('/admin/talivo/app/')
  })
})
