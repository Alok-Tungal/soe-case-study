<?php

use App\Http\Controllers\SoeCockpitController;
use Illuminate\Support\Facades\Route;

Route::middleware(['auth:sanctum'])->prefix('soe')->group(function () {
    Route::post('/dispatch', [SoeCockpitController::class, 'authorizeAndDispatch']);
    Route::post('/policy/oa-cap', [SoeCockpitController::class, 'updateOaCap']);
    Route::get('/ledger/verify', [SoeCockpitController::class, 'ledgerStatus']);
});
