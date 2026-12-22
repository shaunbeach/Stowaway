/** The page runs in the Stowaway app's window, not in a browser. */
export const inApp = location.protocol === 'stowaway:'

/**
 * Only the app answers questions about past requests; so does `npm run dev`,
 * to work on that page. The server itself does not.
 */
export const hasHistory = inApp || import.meta.env.DEV

/** Where the readings come from until another address is typed. */
export const DEFAULT_SERVER = inApp ? 'http://127.0.0.1:8081' : ''

document.documentElement.classList.toggle('in-app', inApp)
