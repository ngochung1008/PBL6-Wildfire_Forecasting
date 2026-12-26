// Client cho tài khoản, điểm quan tâm và quản trị. Phiên nằm trong cookie HttpOnly nên JavaScript không đọc được token;
// mọi yêu cầu ghi kèm header X-VNFire-Client để backend phân biệt với trang lạ (chống CSRF).

export interface AccountUser {
  id: number
  username: string
  email: string | null
  full_name: string
  role: 'admin' | 'user'
}

export interface AppSettings {
  admin_gate: 'required' | 'off'
  /** Công tắc tổng của Điểm quan tâm. Tắt thì ẩn hết giao diện và chặn ghi; dữ liệu cũ vẫn còn. */
  bookmarks_enabled: boolean
}

export interface SessionInfo extends AppSettings {
  registration_enabled: boolean
  user: AccountUser | null
}

export interface BookmarkInput {
  label: string
  lat: number
  lon: number
  province: string | null
  note: string
}

export interface Bookmark extends BookmarkInput {
  id: string
  created_at: string
}

export interface AdminUser extends AccountUser {
  is_active: boolean
  created_at: string
  bookmarks: number
}

export interface AdminUsers {
  total: number
  active: number
  locked: number
  admins: number
  capacity: number
  items: AdminUser[]
}

type ApiBookmark = Omit<Bookmark, 'id'> & { id: number }
type BookmarkList = { items: ApiBookmark[]; limit: number }

/** Lỗi kiểu 422 của FastAPI là một danh sách; lấy câu tiếng Việt đầu tiên. */
function detailOf(body: unknown, status: number): string {
  const d = (body as { detail?: unknown } | null)?.detail
  if (typeof d === 'string') return d
  if (Array.isArray(d)) {
    const msg = String((d[0] as { msg?: string })?.msg ?? '')
    if (msg.startsWith('Value error, ')) return msg.slice('Value error, '.length)
    return 'Thông tin nhập chưa hợp lệ, bạn kiểm tra lại nhé.'
  }
  return `Máy chủ báo lỗi ${status}. Bạn thử lại sau ít phút.`
}

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  let res: Response
  try {
    res = await fetch(`/api/v1${path}`, {
      method,
      credentials: 'same-origin',
      headers: { 'X-VNFire-Client': 'web', ...(body === undefined ? {} : { 'Content-Type': 'application/json' }) },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    throw new Error('Không kết nối được máy chủ. Bạn kiểm tra mạng rồi thử lại.')
  }
  if (!res.ok) {
    // phiên hết hạn, bị khóa giữa chừng, hoặc Admin vừa tắt Điểm quan tâm: báo cho giao diện hỏi lại phiên (đăng nhập sai thì không phải trường hợp này)
    if ((res.status === 401 && !path.startsWith('/auth/')) || (res.status === 403 && path.startsWith('/bookmarks'))) notifySessionLost()
    throw new Error(detailOf(await res.json().catch(() => null), res.status))
  }
  return (res.status === 204 ? undefined : await res.json()) as T
}

export const SESSION_LOST = 'vnfire:session-lost'
export const notifySessionLost = () => window.dispatchEvent(new Event(SESSION_LOST))

const fromApi = (b: ApiBookmark): Bookmark => ({ ...b, id: String(b.id) })
const list = (r: BookmarkList) => ({ items: r.items.map(fromApi), limit: r.limit })

export const accountApi = {
  session: () => call<SessionInfo>('GET', '/auth/session'),
  login: (username: string, password: string) => call<{ user: AccountUser }>('POST', '/auth/login', { username, password }).then((r) => r.user),
  register: (username: string, password: string) => call<{ user: AccountUser }>('POST', '/auth/register', { username, password }).then((r) => r.user),
  changePassword: (current_password: string, new_password: string) =>
    call<{ user: AccountUser }>('POST', '/auth/change-password', { current_password, new_password }).then((r) => r.user),
  logout: () => call<{ ok: boolean }>('POST', '/auth/logout'),
  bookmarks: () => call<BookmarkList>('GET', '/bookmarks').then(list),
  addBookmark: (b: BookmarkInput) => call<ApiBookmark>('POST', '/bookmarks', b).then(fromApi),
  updateBookmark: (id: string, patch: { label?: string; note?: string }) => call<ApiBookmark>('PATCH', `/bookmarks/${id}`, patch).then(fromApi),
  deleteBookmark: (id: string) => call<void>('DELETE', `/bookmarks/${id}`),
  importBookmarks: (items: BookmarkInput[]) =>
    call<BookmarkList & { added: number; duplicates: number; over_limit: number }>('POST', '/bookmarks/import', { items }).then((r) => ({ ...r, ...list(r) })),
  users: () => call<AdminUsers>('GET', '/admin/users'),
  createUser: (u: { username: string; email: string | null; password: string; role: AccountUser['role'] }) => call<AdminUser>('POST', '/admin/users', u),
  updateUser: (id: number, patch: { is_active?: boolean; role?: AccountUser['role'] }) => call<AdminUser>('PATCH', `/admin/users/${id}`, patch),
  resetPassword: (id: number, password: string) => call<AdminUser>('PATCH', `/admin/users/${id}/password`, { password }),
  deleteUser: (id: number) => call<void>('DELETE', `/admin/users/${id}`),
  updateSettings: (patch: Partial<AppSettings>) => call<AppSettings>('PATCH', '/admin/settings', patch),
}
