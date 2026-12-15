/**
 * Auto-synced from FastAPI OpenAPI schema (caisen/api/schemas.py).
 * Regenerate via: npm run generate:api
 */

export interface paths {
  '/api/v1/health': {
    get: {
      responses: {
        200: {
          content: {
            'application/json': components['schemas']['HealthResponse'];
          };
        };
      };
    };
  };
  '/api/v1/scans': {
    get: {
      parameters: {
        query?: {
          page?: number;
        };
      };
      responses: {
        200: {
          content: {
            'application/json': components['schemas']['ScanListResponse'];
          };
        };
      };
    };
    post: {
      requestBody: {
        content: {
          'application/json': components['schemas']['ScanCreateRequest'];
        };
      };
      responses: {
        202: {
          content: {
            'application/json': components['schemas']['ScanCreateResponse'];
          };
        };
      };
    };
  };
  '/api/v1/scans/{scan_id}/results': {
    get: {
      parameters: {
        path: {
          scan_id: string;
        };
        query?: {
          q?: string | null;
          kind?: string | null;
          category?: string | null;
          action?: string | null;
          pattern_types?: string | null;
          timeframes?: string | null;
          page?: number;
          sort?: string;
          order?: string;
        };
      };
      responses: {
        200: {
          content: {
            'application/json': components['schemas']['ScanResultsResponse'];
          };
        };
      };
    };
  };
  '/api/v1/jobs/{job_id}': {
    get: {
      parameters: {
        path: {
          job_id: string;
        };
      };
      responses: {
        200: {
          content: {
            'application/json': components['schemas']['JobStatusResponse'];
          };
        };
      };
    };
  };
  '/api/v1/data/refresh': {
    post: {
      requestBody: {
        content: {
          'application/json': components['schemas']['DataRefreshRequest'];
        };
      };
      responses: {
        202: {
          content: {
            'application/json': components['schemas']['DataRefreshResponse'];
          };
        };
      };
    };
  };
}

export interface components {
  schemas: {
    DecisionAction:
      | 'CONSIDER_BUY'
      | 'WATCH'
      | 'SELL_IF_HELD'
      | 'WAIT'
      | 'INSUFFICIENT_DATA';
    HealthResponse: {
      status: string;
      system: string;
      rule_version: string;
      app_version: string;
      broker_orders: boolean;
      scan_pattern_types: string[];
      recognition_experiment: string;
      recognition_config?: unknown[] | null;
      source_identity: Record<string, unknown>;
      pid: number;
      research_snapshot_date: string;
    };
    ScanCreateRequest: {
      timeframes?: string[] | null;
      kinds?: string[] | null;
      limit?: number | null;
      date_from?: string | null;
      date_to?: string | null;
      pattern_types?: string[] | null;
      experiment?: string | null;
    };
    ScanCreateResponse: {
      job_id: string;
      status: string;
    };
    ScanRunItem: {
      run_id?: string | null;
      job_id?: string | null;
      status: string;
      progress?: number;
      scanned?: number;
      total?: number;
      result_count?: number | null;
      rule_version?: string | null;
      app_version?: string | null;
      created_at?: string | null;
      updated_at?: string | null;
      params?: Record<string, unknown>;
      versions?: Record<string, unknown> | null;
      inventory?: Record<string, unknown> | null;
      error?: string | null;
    };
    ScanListResponse: {
      items: components['schemas']['ScanRunItem'][];
      total: number;
      page: number;
      page_size: number;
    };
    BreakoutAttempt: {
      state?: string;
      started_at?: string | null;
      confirmed_at?: string | null;
      required_close?: number | null;
    };
    PatternThumbnailGeometry: {
      close: [number, number][];
      lines: [number, number][][];
      anchors: [number, number][];
      events: [number, number][];
    };
    ScanPatternSummary: {
      pattern_id?: string | null;
      pattern_type: string;
      direction?: string | null;
      timeframe: string;
      state?: string | null;
      formed_at?: string | null;
      confirmation_date?: string | null;
      parent_id?: string | null;
      is_main_structure?: boolean | null;
      selected_main?: boolean | null;
      execution_suppressed?: boolean | null;
      decision_pattern?: boolean | null;
      breakout_attempt?: components['schemas']['BreakoutAttempt'] | null;
      evidence?: Record<string, unknown>[];
      thumbnail?: components['schemas']['PatternThumbnailGeometry'] | null;
    };
    ScanSelectedPlan: {
      pattern_id?: string | null;
      timeframe?: string | null;
      planned_risk_pct?: number | null;
      measured_target_status?: string | null;
      measured_target_price?: number | null;
      measured_target_method?: string | null;
      strategy_version?: string | null;
      reward_risk?: number | null;
      targets?: number[];
      data_warnings?: string[];
    };
    ScanWatchItem: {
      pattern_id?: string | null;
      timeframe?: string | null;
      pattern_type?: string | null;
      observed_date?: string | null;
      boundary?: number | null;
      distance_atr?: number | null;
    };
    ScanResultRow: {
      summary_version?: number | null;
      code: string;
      kind: string;
      name?: string | null;
      category?: string | null;
      action: string;
      latest_date?: string | null;
      latest_close?: number | null;
      state?: string | null;
      reason_codes?: string[];
      explanation?: string | null;
      error?: string | null;
      data_warnings?: string[];
      analysis_window?: {
        historical?: boolean;
        from?: string | null;
        to?: string | null;
      } | null;
      patterns?: components['schemas']['ScanPatternSummary'][];
      selected_plan?: components['schemas']['ScanSelectedPlan'] | null;
      watch?: components['schemas']['ScanWatchItem'][];
      mini_candles_u8?: string | null;
      mini_bars?: { open: number; close: number; low: number; high: number }[];
    };
    ScanResultsResponse: {
      items: components['schemas']['ScanResultRow'][];
      total: number;
      page: number;
      page_size: number;
      detail_notice: string;
    };
    DataRefreshRequest: {
      code?: string | null;
      kind?: string | null;
      scope?: string | null;
    };
    DataRefreshResponse: {
      job_id: string;
      status: string;
      scope: string;
    };
    JobStatusResponse: {
      job_id?: string | null;
      job_type?: string | null;
      status: string;
      progress?: number;
      scanned?: number | null;
      completed?: number | null;
      total?: number | null;
      result_count?: number | null;
      rule_version?: string | null;
      versions?: Record<string, unknown> | null;
      inventory?: Record<string, unknown> | null;
      error?: string | null;
      pattern_types?: string[] | null;
      results?: unknown[] | null;
      failures?: unknown[] | null;
      success_count?: number | null;
      failure_count?: number | null;
      summary?: Record<string, unknown> | null;
    };
  };
}
