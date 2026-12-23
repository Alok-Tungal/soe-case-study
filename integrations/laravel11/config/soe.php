<?php

return [
    'base_url' => env('SOE_CORE_URL', 'http://127.0.0.1:8080'),
    'token' => env('SOE_SERVICE_TOKEN', ''),
    'timeout_seconds' => (int) env('SOE_HTTP_TIMEOUT', 10),
    'roles' => ['PA', 'OA', 'AIA', 'EA'],
];
