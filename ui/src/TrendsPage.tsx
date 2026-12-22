import { useState } from 'react'
import { Card } from './LivePage.tsx'
import { ReadingHistory } from './NoServer.tsx'
import { LineChart, type Series } from './LineChart.tsx'
import { celsius, fixed, percent, whole } from './format.ts'
import { duration, shortModel } from './history.ts'
import {
  askSetups, askTrends, modelsOf, PROMPT_SIZES, setupName, slowerText, type PromptSize, type TrendDay, type Trends,
} from './trends.ts'
import { useAnswer } from './useAnswer.ts'

const SPANS = [{ days: 14, label: '2 weeks' }, { days: 30, label: '30 days' }, { days: 0, label: 'All' }]

/** How one model's replies changed from day to day. */
export function TrendsPage({ shown, news }: { shown: boolean; news: number }) {
  const [chosen, setChosen] = useState({ model: '', setup: '', prompt: '' as PromptSize, days: 30 })
  const { answer: list, error: listError } = useAnswer(shown ? askSetups : null, String(news))
  const setups = list?.setups.filter(({ kind }) => kind === 'set') ?? []
  const models = modelsOf(setups)
  const model = models.includes(chosen.model) ? chosen.model : models[0] ?? ''
  const mine = setups.filter((setup) => setup.model_id === model)
  const setup = mine.some(({ id }) => id === chosen.setup) ? chosen.setup : ''
  const question = { ...chosen, model, setup }
  const { answer: trends, error } = useAnswer(
    shown && model ? (signal) => askTrends(question, signal) : null, JSON.stringify([question, news]))
  const change = (part: Partial<typeof chosen>) => setChosen({ ...chosen, model, ...part })
  const problem = listError ?? error
  return (
    <>
      <header className="page-head">
        <h1>Trends</h1>
        <div className="filters">
          <select value={model} onChange={(event) => change({ model: event.target.value, setup: '' })} aria-label="Model">
            {models.map((name) => <option key={name} value={name}>{shortModel(name)}</option>)}
          </select>
          <select value={setup} onChange={(event) => change({ setup: event.target.value })} aria-label="Setup">
            <option value="">All settings</option>
            {mine.map((one) => <option key={one.id} value={one.id}>{setupName(one)} ({whole(one.replies)})</option>)}
          </select>
          <select value={chosen.prompt} onChange={(event) => change({ prompt: event.target.value as PromptSize })} aria-label="Prompt size">
            {PROMPT_SIZES.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
          </select>
          <div className="toggle" role="group" aria-label="How far back">
            {SPANS.map(({ days, label }) => (
              <button key={days} aria-pressed={chosen.days === days} onClick={() => change({ days })}>{label}</button>
            ))}
          </div>
        </div>
      </header>
      {problem && <p className="problem" role="alert">{problem}</p>}
      {!problem && !list && <ReadingHistory />}
      {!problem && list && models.length === 0 && (
        <section className="empty"><h2>Nothing to show yet</h2><p>This fills in once a model has written ten replies.</p></section>
      )}
      {trends && model && (trends.days.length > 0 ? <Charts trends={trends} /> : (
        <section className="empty"><h2>No replies like these</h2><p>Try all settings, all prompts, or a longer time.</p></section>
      ))}
    </>
  )
}

/** Noon, so that the days are evenly apart whenever their first reply came. */
const noon = (day: string) => new Date(`${day}T12:00:00`)
const dayLabel = (day: string) => noon(day).toLocaleDateString('en-US', { month: 'short', day: 'numeric' })

function Charts({ trends: { days, slower, compared } }: { trends: Trends }) {
  const replies = days.reduce((sum, day) => sum + day.replies, 0)
  const written = days.reduce((sum, day) => sum + (day.completion_tokens ?? 0), 0)
  const chart = (title: string, axis: (value: number) => string, series: Series[], values: (day: TrendDay) => (number | null)[], fromZero = true) => (
    days.some((day) => values(day).some((value) => value !== null)) && (
      <Card title={title}>
        {series.length > 1 && (
          <ul className="legend">{series.map(({ name, tone }) => <li key={name}><i className={`tone-${tone}`} />{name}</li>)}</ul>
        )}
        <LineChart label={title} height={150} fromZero={fromZero} dots axis={axis} series={series} leastSpan={fromZero ? 0 : 10}
          points={days.map((day) => ({
            at: noon(day.day).getTime(), values: values(day), short: dayLabel(day.day),
            label: `${dayLabel(day.day)}, ${whole(day.replies)} replies${day.hotrod ? `, HotRod ${day.hotrod.replaceAll(',', ' and ')}` : ''}`,
          }))} />
      </Card>
    )
  )
  const plain = (value: number) => value.toLocaleString('en-US')
  const seconds = (value: number) => `${plain(value / 1000)} s`
  const one = (name: string, format: (value: number) => string): Series[] => [{ name, tone: 'one', format }]
  return (
    <div className="readings">
      <Lately slower={slower} compared={compared} />
      <p className="note lead-note">
        {whole(replies)} replies on {days.length} {days.length === 1 ? 'day' : 'days'}, {whole(written)} tokens written.
        Speeds are those of the middle reply of each day.
      </p>
      <section className="cards two" aria-label="Day by day">
        {chart('Writing speed, tok/s', plain, one('Writing', (v) => `${fixed(v, 1)} tok/s`), (day) => [day.decode_tok_s])}
        {chart('Reading speed, tok/s', plain, one('Reading', (v) => `${fixed(v, 0)} tok/s`), (day) => [day.prefill_tok_s])}
        {chart('Wait for the first token', seconds, one('Wait', duration), (day) => [day.ttft_ms])}
        {chart('Where the experts were', (v) => `${Math.round(v * 100)}%`, [
          { name: 'In memory', tone: 'one', format: percent }, { name: 'HotRod stand-in', tone: 'two', format: percent },
          { name: 'Read from the SSD', tone: 'three', format: percent },
        ], (day) => [day.exact_hit_rate, day.standin_rate, day.miss_rate])}
        {chart('Hottest the GPU got', celsius, one('GPU', celsius), (day) => [day.gpu_temp_c], false)}
        {chart('Prompt size, tokens', plain, one('Prompt', (v) => `${whole(v)} tokens`), (day) => [day.prompt_tokens])}
      </section>
    </div>
  )
}

function Lately({ slower, compared }: { slower: Trends['slower']; compared: number }) {
  if (slower.length === 0) {
    return (
      <p className="card lately">
        <span className="mark good" aria-hidden="true">{compared > 0 ? '✓' : '–'}</span>
        {compared > 0 ? 'Nothing got slower in the last week, against the 30 days before it.'
          : 'Too few like replies in the last week to say whether anything got slower.'}
      </p>
    )
  }
  return (
    <section className="card lately-list">
      <h2><span className="mark worse" aria-hidden="true">▼</span> Slower in the last week than in the 30 days before</h2>
      <ul>
        {slower.slice(0, 5).map((finding) => {
          const { what, change, detail } = slowerText(finding)
          return <li key={what + detail}><b>{what} {change}</b> <span className="note">{detail}</span></li>
        })}
      </ul>
    </section>
  )
}
