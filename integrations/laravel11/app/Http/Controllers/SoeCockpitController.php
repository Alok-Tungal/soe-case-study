<?php

namespace App\Http\Controllers;

use App\Services\SoePerimeterClient;
use Illuminate\Http\JsonResponse;
use Illuminate\Http\Request;

class SoeCockpitController extends Controller
{
    public function __construct(private readonly SoePerimeterClient $soe) {}

    public function authorizeAndDispatch(Request $request): JsonResponse
    {
        $data = $request->validate([
            'task_id' => 'required|string|max:128',
            'role' => 'required|in:PA,OA,AIA,EA',
            'prompt' => 'required|string',
            'proposed_action' => 'required|array',
            'retrieval_scores' => 'sometimes|array',
            'off_subspace_residual' => 'sometimes|numeric',
            'h1_conflict' => 'sometimes|boolean',
            'llm_prose' => 'sometimes|nullable|string',
        ]);

        $auth = $this->soe->authorize($data);
        $verdict = $auth['gate_state']['verdict'] ?? 'BLOCK';

        if ($verdict !== 'PASS') {
            return response()->json([
                'status' => $verdict,
                'authorization' => $auth,
                'execution' => null,
            ], 200);
        }

        $exec = $this->soe->execute($auth['gate_state'], $data['llm_prose'] ?? null);

        return response()->json([
            'status' => 'EXECUTED',
            'authorization' => $auth,
            'execution' => $exec,
        ], 200);
    }

    public function updateOaCap(Request $request): JsonResponse
    {
        $data = $request->validate([
            'max_auto_approve_usd' => 'required|numeric|gt:0',
        ]);

        return response()->json($this->soe->updateOaCap((float) $data['max_auto_approve_usd']));
    }

    public function ledgerStatus(): JsonResponse
    {
        return response()->json($this->soe->verifyLedger());
    }
}
