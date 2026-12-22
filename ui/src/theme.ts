/** Light or dark, whatever the Mac is set to, or as the Mac is. */
export type Theme = 'auto' | 'light' | 'dark'

export const THEMES: Theme[] = ['auto', 'light', 'dark']
const THEME_KEY = 'stowaway.theme'

export const themeOf = (saved: string | null): Theme => THEMES.find((theme) => theme === saved) ?? 'auto'

export const savedTheme = () => themeOf(localStorage.getItem(THEME_KEY))

type AppWindow = { webkit?: { messageHandlers?: { theme?: { postMessage(theme: Theme): void } } } }

export function applyTheme(theme: Theme) {
  if (theme === 'auto') localStorage.removeItem(THEME_KEY)
  else localStorage.setItem(THEME_KEY, theme)
  document.documentElement.dataset.theme = theme
  // The app's window follows, with its menus and panels.
  ;(window as AppWindow).webkit?.messageHandlers?.theme?.postMessage(theme)
}
