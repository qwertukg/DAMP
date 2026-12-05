// Поток счёта пробной страницы «нечёткий поиск в браузере»: память текста строится и отвечает здесь, страница не
// замирает. Сообщения: build {raw, widths} → progress {step} … built {summary}; see {text} → seen {sight};
// compare {first, second} → compared {levels}; ошибка — failed {error}. Поле id возвращается как пришло.
'use strict';
importScripts('engine.js');

let memory = null;

self.onmessage = (event) => {
  const message = event.data;
  try {
    if (message.type === 'build') {
      const started = performance.now();
      const options = message.widths && message.widths.length ? {widths: message.widths} : {};
      memory = new self.DampText.Memory(options).build(message.raw, (step) => self.postMessage({type: 'progress', id: message.id, step}));
      self.postMessage({type: 'built', id: message.id, summary: memory.summary(), ms: performance.now() - started});
    } else if (message.type === 'see') {
      self.postMessage({type: 'seen', id: message.id, sight: memory ? memory.see(message.text) : null});
    } else if (message.type === 'compare') {
      self.postMessage({type: 'compared', id: message.id, levels: memory ? memory.closeness(message.first, message.second) : null});
    }
  } catch (error) {
    self.postMessage({type: 'failed', id: message.id, error: String(error && error.message ? error.message : error)});
  }
};
