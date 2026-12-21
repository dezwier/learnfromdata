// Keep the shade tied to the model, even when a cheaper model is selected.
export function modelColor(model: string) {
  if (model.includes('astra')) return '#063e2b'
  if (model.includes('sol')) return '#086442'
  if (model.includes('terra')) return '#158454'
  if (model.includes('luna')) return '#84d9a1'
  if (model.includes('sunburst')) return '#106746'
  if (model.includes('flare')) return '#62c18a'
  if (model.includes('mini')) return '#b9edc9'
  return '#459b71'
}

export function modelStyle(model: string) {
  const backgroundColor = modelColor(model)
  return {
    backgroundColor,
    color: ['#063e2b', '#086442', '#158454', '#106746'].includes(backgroundColor) ? '#ffffff' : '#062819',
  }
}
