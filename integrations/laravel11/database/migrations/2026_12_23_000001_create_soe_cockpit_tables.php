<?php

use Illuminate\Database\Migrations\Migration;
use Illuminate\Database\Schema\Blueprint;
use Illuminate\Support\Facades\Schema;

return new class extends Migration {
    public function up(): void
    {
        Schema::create('soe_vault_documents', function (Blueprint $table) {
            $table->string('vault_name', 32);
            $table->string('doc_id', 128);
            $table->text('content');
            $table->text('metadata_json');
            $table->string('updated_at', 64);
            $table->primary(['vault_name', 'doc_id']);
        });

        Schema::create('soe_issued_certificates', function (Blueprint $table) {
            $table->string('prov_sha256', 128)->primary();
            $table->string('cert_digest', 128);
            $table->string('task_id', 128)->index();
            $table->string('role', 16)->index();
            $table->string('verdict', 32);
            $table->string('created_at', 64);
        });

        Schema::create('soe_policy_state', function (Blueprint $table) {
            $table->string('policy_key', 64)->primary();
            $table->string('policy_value', 256);
            $table->string('updated_at', 64);
        });
    }

    public function down(): void
    {
        Schema::dropIfExists('soe_policy_state');
        Schema::dropIfExists('soe_issued_certificates');
        Schema::dropIfExists('soe_vault_documents');
    }
};
