'use strict';
// Broadcast only a refresh signal. Questions and responses remain in their own tabs.
const modelPolicy = {
  channel: typeof BroadcastChannel === 'function' ? new BroadcastChannel('gpu-flow-offline-r3') : null,
};
