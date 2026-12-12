import { useEffect, useMemo, useState, type FormEvent } from 'react'
import { useQuery } from '@tanstack/react-query'
import { adminQueryKeys } from '../lib/adminQueryKeys'
import {
  getConceptAdminTopics,
  updateConceptAdmin,
  type ConceptAdminTopicSummary,
} from '../lib/contracts/adminConceptContract'
import type { ConceptRow } from '../lib/contracts/adminCardsContract'

type ConceptEditModalProps = {
  row: ConceptRow
  onClose: () => void
  onSaved: (message: string) => void
}

function fieldValue(value: string | null | undefined): string {
  return value ?? ''
}

function topicIcon(topic: ConceptAdminTopicSummary): string {
  const icon = topic.icon?.trim()
  return icon ? icon : '📁'
}

export function ConceptEditModal({ row, onClose, onSaved }: ConceptEditModalProps) {
  const [term, setTerm] = useState(fieldValue(row.term))
  const [description, setDescription] = useState(fieldValue(row.description))
  const [exampleSentence, setExampleSentence] = useState(fieldValue(row.example_sentence))
  const [cefr, setCefr] = useState(fieldValue(row.cefr))
  const [wordType, setWordType] = useState(fieldValue(row.word_type))
  const [attribution, setAttribution] = useState(fieldValue(row.attribution))
  const [selectedTopicIds, setSelectedTopicIds] = useState<number[]>(() =>
    row.topics.map((topic) => topic.id),
  )
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  const topicsQuery = useQuery({
    queryKey: adminQueryKeys.conceptTopics(),
    queryFn: async () => (await getConceptAdminTopics()).items,
  })

  const allTopics = topicsQuery.data ?? []
  const topicsLoading = topicsQuery.isPending

  const selectedSet = useMemo(() => new Set(selectedTopicIds), [selectedTopicIds])

  useEffect(() => {
    setTerm(fieldValue(row.term))
    setDescription(fieldValue(row.description))
    setExampleSentence(fieldValue(row.example_sentence))
    setCefr(fieldValue(row.cefr))
    setWordType(fieldValue(row.word_type))
    setAttribution(fieldValue(row.attribution))
    setSelectedTopicIds(row.topics.map((topic) => topic.id))
    setErr(null)
  }, [row])

  function toggleTopic(topicId: number) {
    setSelectedTopicIds((current) => {
      if (current.includes(topicId)) {
        return current.filter((id) => id !== topicId)
      }
      return [...current, topicId]
    })
  }

  async function onSubmit(e: FormEvent) {
    e.preventDefault()
    if (!term.trim()) {
      setErr('Term is required')
      return
    }
    setBusy(true)
    setErr(null)
    try {
      const result = await updateConceptAdmin(row.id, {
        term: term.trim(),
        description: description.trim() || null,
        example_sentence: exampleSentence.trim() || null,
        cefr: cefr.trim() || null,
        word_type: wordType.trim() || null,
        attribution: attribution.trim() || null,
        topic_ids: selectedTopicIds,
      })
      const msg = result.lemmas_regenerated
        ? `Concept updated. Regenerating lemmas for ${result.languages_regenerated} language(s) in the background.`
        : 'Concept updated.'
      onClose()
      onSaved(msg)
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : 'Update failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <div
        className="modal modal-concept-edit"
        role="dialog"
        aria-labelledby="concept-edit-title"
        onClick={(e) => e.stopPropagation()}
      >
        <h3 id="concept-edit-title">Edit concept #{row.id}</h3>
        <form className="concept-edit-form" onSubmit={(e) => void onSubmit(e)}>
          <label>
            Term
            <input value={term} onChange={(e) => setTerm(e.target.value)} required />
          </label>
          <label>
            Description
            <textarea
              rows={4}
              value={description}
              onChange={(e) => setDescription(e.target.value)}
            />
          </label>
          <label>
            Example sentence
            <textarea
              rows={2}
              value={exampleSentence}
              onChange={(e) => setExampleSentence(e.target.value)}
            />
          </label>
          <div className="concept-edit-form-row">
            <label>
              CEFR
              <input
                value={cefr}
                onChange={(e) => setCefr(e.target.value)}
                maxLength={4}
                placeholder="A1"
              />
            </label>
            <label>
              Word type
              <input
                value={wordType}
                onChange={(e) => setWordType(e.target.value)}
                maxLength={32}
                placeholder="noun"
              />
            </label>
          </div>
          <label>
            Attribution
            <input value={attribution} onChange={(e) => setAttribution(e.target.value)} />
          </label>

          <fieldset className="concept-edit-topics">
            <legend>Topics</legend>
            {topicsLoading ? (
              <p className="muted">Loading topics…</p>
            ) : allTopics.length === 0 ? (
              <p className="muted">No topics</p>
            ) : (
              <div className="concept-edit-topic-grid">
                {allTopics.map((topic) => {
                  const selected = selectedSet.has(topic.id)
                  return (
                    <button
                      key={topic.id}
                      type="button"
                      className={
                        selected
                          ? 'concept-edit-topic-btn selected'
                          : 'concept-edit-topic-btn'
                      }
                      title={topic.name}
                      aria-pressed={selected}
                      onClick={() => toggleTopic(topic.id)}
                    >
                      <span className="concept-edit-topic-icon" aria-hidden>
                        {topicIcon(topic)}
                      </span>
                      <span className="concept-edit-topic-name">{topic.name}</span>
                    </button>
                  )
                })}
              </div>
            )}
          </fieldset>

          <p className="muted concept-edit-hint">
            Only changes to term, description, or example sentence regenerate existing
            lemmas. Topics, CEFR, word type, and attribution do not.
          </p>
          {err && <p className="error">{err}</p>}
          <div className="modal-actions">
            <button type="button" className="btn ghost" disabled={busy} onClick={onClose}>
              Cancel
            </button>
            <button type="submit" className="btn primary" disabled={busy}>
              {busy ? 'Saving…' : 'Save'}
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
