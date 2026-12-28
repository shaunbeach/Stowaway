import { useState, type ReactNode } from 'react'
import { ReadingHistory } from './NoServer.tsx'
import { LineChart, type Series } from './LineChart.tsx'
import { SlotFit } from './SlotFit.tsx'
import { TradeOff } from './TradeOff.tsx'
import { Waits } from './Waits.tsx'
import { fixed, whole } from './format.ts'
import { shortModel } from './history.ts'
import {
  askExploration, drawnSettings, heatLabel, heatWords, settingLabel, settingTones, waitHeadline,
  type Exploration, type HeatAnswer, type HotRodSetting, type WaitsBy,
} from './explore.ts'
import { askSetups, modelsOf, PROMPT_SIZES, type PromptSize, type SetupFacts } from './trends.ts'
import { useAnswer } from './useAnswer.ts'

/** What a model's speed and waits depend on, over every reply recorded with it. */
export function ExplorePage({ shown, news, onSetup }: { shown: boolean; news: number; onSetup: (setup: SetupFacts) => void }) {
  const [chosen, setChosen] = useState({ model: '', prompt: '' as PromptSize })
  const { answer: list, error: listError } = useAnswer(shown ? askSetups : null, String(news))
  const setups = list?.setups.filter(({ kind }) => kind === 'set') ?? []
  const models = modelsOf(setups)
  const model = models.includes(chosen.model) ? chosen.model : models[0] ?? ''
  const { answer, error } = useAnswer(
    shown && model ? (signal) => askExploration(model, chosen.prompt, signal) : null, JSON.stringify([model, chosen.prompt, news]))
  const problem = listError ?? error
  return (
    <>
      <header className="page-head">
        <h1>Explore</h1>
        {models.length > 0 && (
          <div className="filters">
            <select value={model} onChange={(event) => setChosen({ ...chosen, model: event.target.value })} aria-label="Model">
              {models.map((name) => <option key={name} value={name}>{shortModel(name)}</option>)}
            </select>
            <select value={chosen.prompt} onChange={(event) => setChosen({ ...chosen, prompt: event.target.value as PromptSize })} aria-label="Prompt size">
              {PROMPT_SIZES.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
            </select>
          </div>
        )}
      </header>
      {problem && <p className="problem" role="alert">{problem}</p>}
      {!problem && (!list || (model && !answer)) && <ReadingHistory />}
      {!problem && list && models.length === 0 && (
        <section className="empty"><h2>Nothing to explore yet</h2><p>This fills in once a model has written ten replies.</p></section>
      )}
      {answer && model && (
        <Findings answer={answer} model={model} prompt={chosen.prompt} news={news}
          toneOf={settingTones(setups.filter((setup) => setup.model_id === model))} onSetup={onSetup} />
      )}
    </>
  )
}

function Findings({ answer: { setups, heat, waits, layout_fit }, model, prompt, news, toneOf, onSetup }: {
  answer: Exploration; model: string; prompt: PromptSize; news: number
  toneOf: (setting: HotRodSetting) => string; onSetup: (setup: SetupFacts) => void
}) {
  if (setups.length === 0 && waits.read.length === 0 && (layout_fit?.layouts.length ?? 0) === 0) {
    return <section className="empty"><h2>No replies like these</h2><p>Try all prompts.</p></section>
  }
  return (
    <div className="readings">
      {setups.length > 0 && <TradeOff setups={setups} toneOf={toneOf} onSetup={onSetup} />}
      <section className="cards two">
        <Heat heat={heat} toneOf={toneOf} />
        <FirstToken waits={waits} />
      </section>
      <SlotFit key={`${model}~${prompt}`} model={model} prompt={prompt} fit={layout_fit} news={news} />
    </div>
  )
}

/** A card that says what it found, with a switch between two ways to look. */
function Finding<Way extends string>({ title, headline, ways, way, onWay, children }: {
  title: string; headline: string; ways: { id: Way; label: string }[]; way: Way; onWay: (way: Way) => void; children: ReactNode
}) {
  return (
    <section className="card finding">
      <header>
        <h2>{title}</h2>
        {ways.length > 1 && (
          <div className="toggle" role="group" aria-label={title}>
            {ways.map(({ id, label }) => <button key={id} aria-pressed={way === id} onClick={() => onWay(id)}>{label}</button>)}
          </div>
        )}
      </header>
      <p className="says" aria-live="polite">{headline}</p>
      {children}
    </section>
  )
}

const speed = (value: number) => `${fixed(value, 1)} tok/s`

function Heat({ heat, toneOf }: { heat: HeatAnswer; toneOf: (setting: HotRodSetting) => string }) {
  const [way, setWay] = useState<'all' | 'held'>('all')
  const { levels } = heat
  if (levels.length < 2) {
    return (
      <section className="card finding">
        <header><h2>Does heat slow it down?</h2></header>
        <p className="note">Not enough readings yet: this needs 30 replies each on a cool and on a warm Mac.</p>
      </section>
    )
  }
  const drawn = drawnSettings(heat)
  const several = drawn.length > 1
  const holding = several && way === 'held'
  const { headline, notes } = heatWords(heat, holding)
  const series: Series[] = holding
    ? drawn.map((setting) => ({ name: settingLabel(setting), tone: toneOf(setting), format: speed }))
    : [{ name: 'All', tone: 'ink', format: speed }]
  return (
    <Finding title="Does heat slow it down?" headline={headline} way={way} onWay={setWay}
      ways={several ? [{ id: 'all', label: 'All replies' }, { id: 'held', label: 'Hold HotRod constant' }] : []}>
      <LineChart label="Writing speed by how hot the Mac was" height={210} fromZero dots named missing="too few replies" series={series}
        axis={(value) => value.toLocaleString('en-US')}
        points={levels.map(({ level, replies, decode_tok_s }, i) => ({
          at: i, short: heatLabel(level), label: `${heatLabel(level)}, ${whole(replies)} replies`,
          values: holding ? drawn.map((setting) => setting.levels[i]?.decode_tok_s ?? null) : [decode_tok_s],
        }))} />
      <p className="note axis-name">
        Heat when the reply began. Writing speed of the middle reply, tok/s{holding && ', one line for each HotRod budget'}.
      </p>
      {notes.map((note, i) => <p key={note} className={i === 1 && !holding ? 'note caution' : 'note'}>
        {i === 1 && !holding && <span aria-hidden="true">▲ </span>}{note}
      </p>)}
    </Finding>
  )
}

function FirstToken({ waits }: { waits: Exploration['waits'] }) {
  const [by, setBy] = useState<WaitsBy>('read')
  const groups = waits[by]
  if (groups.length === 0) return null
  return (
    <Finding title="What makes the first token late?" headline={waitHeadline(groups, by)} way={by} onWay={setBy}
      ways={[{ id: 'read', label: 'By tokens to read' }, { id: 'prompt', label: 'By whole prompt' }]}>
      <Waits groups={groups} by={by} />
      <p className="note">
        {by === 'read' ? 'The prompt cache remembers what was read before. Only the rest has to be read.'
          : 'A long prompt that is mostly in the prompt cache is quick, so its length says little.'}
      </p>
    </Finding>
  )
}
