// CascadeGate k6 load test (#17), against mock providers by default.
//
//   k6 run deploy/k6/load-test.js
//   BASE_URL=http://localhost:8000 RPS=20 DURATION=30s k6 run deploy/k6/load-test.js
//
// Mock mode is deterministic and free; numbers measure gateway overhead,
// not real provider latency. Label any recorded results with the
// environment (see deploy/k6/results-*.md for the format).
import http from 'k6/http';
import { check } from 'k6';

const BASE_URL = __ENV.BASE_URL || 'http://localhost:8000';
const RPS = parseInt(__ENV.RPS || '20', 10);
const DURATION = __ENV.DURATION || '30s';

export const options = {
  scenarios: {
    chat: {
      executor: 'constant-arrival-rate',
      rate: RPS,
      timeUnit: '1s',
      duration: DURATION,
      preAllocatedVUs: 20,
      maxVUs: 50,
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.01'],
    http_req_duration: ['p(95)<500'],
  },
};

const prompts = [
  'What is the capital of France?',
  'Explain photosynthesis in one line',
  'List three colors, return only JSON',
  'Write a haiku about rain',
];

export default function () {
  const prompt = prompts[Math.floor(Math.random() * prompts.length)];
  const res = http.post(
    `${BASE_URL}/v1/chat/completions`,
    JSON.stringify({
      model: 'cascadegate/auto',
      messages: [{ role: 'user', content: prompt }],
    }),
    {
      headers: {
        'Content-Type': 'application/json',
        // Rotating tenants: the default policy rate-limits one tenant
        // to 60 req/min, which would measure the limiter, not the
        // gateway. Raise requests_per_minute in policy.yaml to load
        // test a single tenant honestly.
        'X-Tenant-Id': `loadtest-${__VU}-${__ITER % 100}`,
      },
    },
  );
  check(res, {
    'status is 200': (r) => r.status === 200,
    'has route trace': (r) => !!r.headers['X-Attempt-Trace'],
  });
}
