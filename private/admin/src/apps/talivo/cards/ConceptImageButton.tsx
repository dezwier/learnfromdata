import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { regenerateConceptImageAdmin, uploadConceptImageAdmin } from '../lib/contracts/adminConceptContract'
import { assetUrl } from '../../../lib/config'

/** The concepts table's Image button: hover to preview, then regenerate or upload. */

function appendQueryParam(url: string, key: string, value: string | number): string {
  const sep = url.includes('?') ? '&' : '?'
  return `${url}${sep}${key}=${value}`
}

function previewImageSrc(imageUrl: string | null, cacheBust: number): string | null {
  if (imageUrl == null || imageUrl === '') return null
  const base =
    imageUrl.startsWith('blob:') || imageUrl.startsWith('http://') || imageUrl.startsWith('https://')
      ? imageUrl
      : assetUrl(imageUrl)
  return cacheBust > 0 ? appendQueryParam(base, 't', cacheBust) : base
}

export function ConceptImageButton({
  conceptId,
  imageUrl: initialImageUrl,
  onImageUpdated,
}: {
  conceptId: number
  imageUrl: string | null
  onImageUpdated: () => void
}) {
  const btnRef = useRef<HTMLButtonElement>(null)
  const popoverRef = useRef<HTMLDivElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const hideTimerRef = useRef<number | null>(null)
  const hideSuppressedRef = useRef(false)
  const [open, setOpen] = useState(false)
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null)
  const [imageUrl, setImageUrl] = useState(initialImageUrl)
  const [cacheBust, setCacheBust] = useState(0)
  const [regenerating, setRegenerating] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [actionErr, setActionErr] = useState<string | null>(null)
  const imageBusy = regenerating || uploading

  useEffect(() => {
    setImageUrl(initialImageUrl)
  }, [initialImageUrl, conceptId])

  function clearHideTimer() {
    if (hideTimerRef.current != null) {
      window.clearTimeout(hideTimerRef.current)
      hideTimerRef.current = null
    }
  }

  function scheduleHide() {
    if (hideSuppressedRef.current || uploading || regenerating) return
    clearHideTimer()
    hideTimerRef.current = window.setTimeout(() => {
      if (hideSuppressedRef.current || uploading || regenerating) return
      setOpen(false)
      setPos(null)
    }, 120)
  }

  function showPreview() {
    if (!btnRef.current) return
    clearHideTimer()
    const rect = btnRef.current.getBoundingClientRect()
    const width = 240
    const height = 300
    let left = rect.right - width
    left = Math.max(8, Math.min(left, window.innerWidth - width - 8))
    let top = rect.bottom + 6
    if (top + height > window.innerHeight - 8) {
      top = Math.max(8, rect.top - height - 6)
    }
    setPos({ top, left })
    setOpen(true)
  }

  async function onRegenerate() {
    setRegenerating(true)
    setActionErr(null)
    try {
      const result = await regenerateConceptImageAdmin(conceptId)
      setImageUrl(result.image_url)
      setCacheBust(Date.now())
      onImageUpdated()
    } catch (e: unknown) {
      setActionErr(e instanceof Error ? e.message : 'Regenerate failed')
    } finally {
      setRegenerating(false)
    }
  }

  function openFilePicker() {
    clearHideTimer()
    hideSuppressedRef.current = true
    fileInputRef.current?.click()
  }

  async function onUploadSelected(file: File | undefined) {
    if (!file) {
      hideSuppressedRef.current = false
      return
    }
    if (imageBusy) {
      hideSuppressedRef.current = false
      return
    }
    setUploading(true)
    setActionErr(null)
    clearHideTimer()
    setOpen(true)
    try {
      const blob = await uploadConceptImageAdmin(conceptId, file)
      const localPreview = URL.createObjectURL(blob)
      setImageUrl(localPreview)
      setCacheBust(Date.now())
      onImageUpdated()
    } catch (e: unknown) {
      setActionErr(e instanceof Error ? e.message : 'Upload failed')
    } finally {
      setUploading(false)
      hideSuppressedRef.current = false
      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }
    }
  }

  useEffect(() => {
    function onWindowFocus() {
      if (hideSuppressedRef.current && !uploading && !regenerating) {
        hideSuppressedRef.current = false
      }
    }
    window.addEventListener('focus', onWindowFocus)
    return () => window.removeEventListener('focus', onWindowFocus)
  }, [uploading, regenerating])

  useEffect(() => () => clearHideTimer(), [])

  const previewSrc = previewImageSrc(imageUrl, cacheBust)

  return (
    <>
      <input
        ref={fileInputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp,image/*"
        className="concept-image-upload-input"
        onChange={(e) => void onUploadSelected(e.target.files?.[0])}
      />
      <button
        ref={btnRef}
        type="button"
        className="btn-sm"
        title="Hover to preview image"
        onMouseEnter={showPreview}
        onMouseLeave={scheduleHide}
        onFocus={showPreview}
        onBlur={scheduleHide}
      >
        Image
      </button>
      {open && pos &&
        createPortal(
          <div
            ref={popoverRef}
            className="concept-image-preview"
            style={{ top: pos.top, left: pos.left }}
            onMouseEnter={clearHideTimer}
            onMouseLeave={scheduleHide}
          >
            {previewSrc ? (
              <img src={previewSrc} alt="" />
            ) : (
              <p className="concept-image-preview-empty muted">No image</p>
            )}
            <div className="concept-image-preview-actions">
              <button
                type="button"
                className="btn-sm"
                disabled={imageBusy}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => void onRegenerate()}
              >
                {regenerating ? 'Regenerating…' : 'Regenerate'}
              </button>
              <button
                type="button"
                className="btn-sm"
                disabled={imageBusy}
                onMouseDown={(e) => e.preventDefault()}
                onClick={openFilePicker}
              >
                {uploading ? 'Uploading…' : 'Upload'}
              </button>
            </div>
            {actionErr && <p className="error concept-image-regen-err">{actionErr}</p>}
          </div>,
          document.body,
        )}
    </>
  )
}
