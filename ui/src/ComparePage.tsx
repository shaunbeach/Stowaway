import { useState } from 'react'
import { Card } from './LivePage.tsx'
import { ReadingHistory } from './NoServer.tsx'
import { fixed, whole } from './format.ts'
import { shortModel } from './history.ts'
import {
  askComparison, askSetups, dates, daysApart, firstPair, headline, MEASURES, modelsOf, promptsDiffer, PROMPT_SIZES, settingName,
  settingText, setupName, setupTitle, verdict, type Comparison, type PromptSize, type Setup, type Side,
} from './trends.ts'
import { useAnswer } from './useAnswer.ts'

/** Two setups or builds side by side, over every reply recorded with them. */
export function ComparePage({ shown, news }: { shown: boolean; news: number }) {
  const [chosen, setChosen] = useState<{ a: string; b: string } | null>(null)
  const [prompt, setPrompt] = useState<PromptSize>('')
  const { answer: list, error: listError } = useAnswer(shown ? askSetups : null, String(news))
  const setups = list?.setups ?? []
  const pair = chosen ?? firstPair(setups)
  const find = (id: string | undefined) => setups.find((setup) => setup.id === id)
  const [a, b] = [find(pair?.a), find(pair?.b)]
  const { answer, error } = useAnswer(
    shown && a && b ? (signal) => askComparison(a.id, b.id, prompt, signal) : null, JSON.stringify([a?.id, b?.id, prompt, news]))
  const problem = listError ?? error
  return (
    <>
      <header className="page-head">
        <h1>Compare</h1>
        {a && b && (
          <div className="filters">
            <Choice side="A" setups={setups} value={a.id} onChoose={(id) => setChosen({ a: id, b: b.id })} />
            <button onClick={() => setChosen({ a: b.id, b: a.id })} aria-label="Swap A and B" title="Swap A and B">⇄</button>
            <Choice side="B" setups={setups} value={b.id} onChoose={(id) => setChosen({ a: a.id, b: id })} />
            <select value={prompt} onChange={(event) => setPrompt(event.target.value as PromptSize)} aria-label="Prompt size">
              {PROMPT_SIZES.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
            </select>
          </div>
        )}
      </header>
      {problem && <p className="problem" role="alert">{problem}</p>}
      {!problem && !list && <ReadingHistory />}
      {!problem && list && !(a && b) && (
        <section className="empty">
          <h2>Nothing to compare yet</h2>
          <p>This needs ten replies each with two models, HotRod budgets or slot counts.</p>
        </section>
      )}
      {a && b && answer && <Result answer={answer} a={a} b={b} />}
    </>
  )
}

function Choice({ side, setups, value, onChoose }: {
  side: 'A' | 'B'; setups: Setup[]; value: string; onChoose: (id: string) => void
}) {
  return (
    <label className="side">
      <span className={`letter ${side}`}>{side}</span>
      <select value={value} onChange={(event) => onChoose(event.target.value)}>
        {modelsOf(setups).map((model) => (
          <optgroup key={model} label={shortModel(model)}>
            {setups.filter((setup) => setup.model_id === model).map((setup) => (
              <option key={setup.id} value={setup.id}>{setupName(setup)} ({whole(setup.replies)})</option>
            ))}
          </optgroup>
        ))}
      </select>
    </label>
  )
}

function Result({ answer, a, b }: { answer: Comparison; a: Setup; b: Setup }) {
  const { measures, settings, together } = answer
  const apart = daysApart(together)
  // The table and the chart hold what was asked for; the rest of the reader's
  // measures are for programs.
  const shown = Object.keys(MEASURES).flatMap((name) => measures.find((measure) => measure.name === name) ?? [])
  return (
    <div className="readings">
      {apart && <p className="notice" role="note"><span aria-hidden="true">▲</span> {apart}</p>}
      <section className="card">
        <p className="figure headline">{headline(measures, answer.a, answer.b, together)}</p>
        {promptsDiffer(measures) && (
          <p className="note caution"><span aria-hidden="true">▲</span> The prompts differ in size, which alone changes speed. Choose one size above for a fairer comparison.</p>
        )}
        <Spreads a={answer.a} b={answer.b} names={[setupTitle(a), setupTitle(b)]} />
      </section>
      <section className="card">
        <h2>The middle reply of each</h2>
        <table className="compared">
          <thead><tr><th /><th><span className="letter A">A</span></th><th><span className="letter B">B</span></th><th>B against A</th></tr></thead>
          <tbody>
            {shown.map((measure) => {
              const { label, format } = MEASURES[measure.name]!
              const found = verdict(measure)
              return (
                <tr key={measure.name}>
                  <th scope="row">{label}</th>
                  <td>{measure.a === null ? '–' : format(measure.a)}</td>
                  <td>{measure.b === null ? '–' : format(measure.b)}</td>
                  <td className={found?.tone}>
                    {found ? <>{found.tone !== 'same' && <span aria-hidden="true">{found.tone === 'better' ? '✓ ' : '✕ '}</span>}{found.text}</> : '–'}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </section>
      {settings.length > 0 && (
        <Card title="What was set differently">
          <table className="compared">
            <tbody>
              {settings.map(({ setting, A, B }) => (
                <tr key={setting}>
                  <th scope="row">{settingName(setting)}</th><td>{settingText(setting, A)}</td><td>{settingText(setting, B)}</td><td />
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
    </div>
  )
}

/** Writing speed: a thick bar for the middle half of the replies, a thin one for eight in ten. */
function Spreads({ a, b, names }: { a: Side; b: Side; names: [string, string] }) {
  const most = Math.max(...(a.speeds ?? [0]), ...(b.speeds ?? [0]))
  if (most === 0) return null
  const end = Math.ceil(most / 5) * 5
  const at = (speed: number) => `${(speed / end) * 100}%`
  return (
    <div className="spreads" role="group" aria-label="Writing speed">
      {[a, b].map(({ speeds, replies, first_ms, last_ms }, i) => {
        const [low = 0, quarter = 0, middle = 0, most = 0, high = 0] = speeds ?? []
        const letter = i === 0 ? 'A' : 'B'
        return (
          <div key={letter} className="spread">
            <p><span className={`letter ${letter}`}>{letter}</span> {names[i]} <span className="note">{whole(replies)} replies, {dates(first_ms, last_ms)}</span></p>
            {speeds && (
              <div className="spread-row">
                <div className="spread-plot" title={`Eight in ten replies: ${fixed(low, 1)} to ${fixed(high, 1)} tok/s. The middle half: ${fixed(quarter, 1)} to ${fixed(most, 1)}.`}>
                  <span className={`whisker side-${letter}`} style={{ left: at(low), width: at(high - low) }} />
                  <span className={`box side-${letter}`} style={{ left: at(quarter), width: at(most - quarter) }} />
                  <span className="middle" style={{ left: at(middle) }} />
                </div>
                <b>{fixed(middle, 1)} <small>tok/s</small></b>
              </div>
            )}
          </div>
        )
      })}
      <div className="spread-row axis note"><div className="spread-plot"><span>0</span><span>{end / 2}</span><span>{end} tok/s</span></div><b /></div>
      <p className="note">
        Thick: the middle half of the replies. Thin: eight in ten. Line: the middle one. These are replies from daily use:
        Stowaway itself and what was asked may have changed between them too.
      </p>
    </div>
  )
}
