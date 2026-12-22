import { useEffect, useState } from 'react'

/**
 * The answer to a question about the history, asked again when `asked` changes.
 * The one before stays until the next is here, so nothing blinks. A null
 * question is not asked.
 */
export function useAnswer<Answer>(question: ((signal: AbortSignal) => Promise<Answer>) | null, asked: string) {
  const [answer, setAnswer] = useState<Answer | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    if (!question) return
    const abort = new AbortController()
    question(abort.signal).then((found) => { setAnswer(found); setError(null) },
      (problem: Error) => { if (!abort.signal.aborted) setError(problem.message) })
    return () => abort.abort()
    // The question is a new function each time; `asked` says when it is another one.
  }, [asked, question === null])
  return { answer, error }
}
