<?php

namespace App\Services;

use Illuminate\Http\Client\PendingRequest;
use Illuminate\Support\Facades\Http;

class SoePerimeterClient
{
    private function client(): PendingRequest
    {
        return Http::baseUrl(config('soe.base_url'))
            ->timeout(config('soe.timeout_seconds', 10))
            ->acceptJson()
            ->withHeaders([
                'X-SOE-Token' => (string) config('soe.token'),
            ]);
    }

    public function health(): array
    {
        return $this->client()->get('/health')->throw()->json();
    }

    public function upsertVaultDoc(string $role, string $docId, string $content, array $metadata = []): array
    {
        return $this->client()
            ->post("/v1/vault/{$role}/upsert", [
                'doc_id' => $docId,
                'content' => $content,
                'metadata' => $metadata,
            ])
            ->throw()
            ->json();
    }

    public function listVaultDocs(string $role): array
    {
        return $this->client()->get("/v1/vault/{$role}")->throw()->json();
    }

    public function updateOaCap(float $maxAutoApproveUsd): array
    {
        return $this->client()
            ->post('/v1/policy/oa-cap', ['max_auto_approve_usd' => $maxAutoApproveUsd])
            ->throw()
            ->json();
    }

    public function authorize(array $payload): array
    {
        return $this->client()->post('/v1/authorize', $payload)->throw()->json();
    }

    public function execute(array $gateState, ?string $llmProse = null): array
    {
        return $this->client()
            ->post('/v1/execute', [
                'gate_state' => $gateState,
                'llm_prose' => $llmProse,
            ])
            ->throw()
            ->json();
    }

    public function verifyLedger(): array
    {
        return $this->client()->get('/v1/ledger/verify')->throw()->json();
    }
}
