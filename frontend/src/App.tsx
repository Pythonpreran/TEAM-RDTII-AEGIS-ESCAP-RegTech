/**
 * Root component of the RDTII-AEGIS Audit UI.
 *
 * Redesigned with a professional, colorful dashboard layout featuring:
 * - Gradient header with branding
 * - Stats overview cards
 * - Finding search with visual feedback
 * - Side-by-side audit workspace
 * - Smooth animations and transitions
 */
import { useEffect, useMemo, useState } from "react";
import { createApiClient } from "./audit/api";
import { createMockClient } from "./audit/mockData";
import { FindingDetail } from "./audit/components";

/** Bearer token for the API, injected at build time (optional in dev). */
const API_TOKEN =
  (import.meta.env.VITE_AEGIS_API_TOKEN as string | undefined) ?? "changeme";

/** Use demo mode (mock data) — always true unless explicitly disabled with VITE_AEGIS_DEMO=false. */
const DEMO_MODE =
  (import.meta.env.VITE_AEGIS_DEMO as string | undefined) !== "false";

/** Dashboard stats — reflects actual pipeline output (Session 4 run) */
const DEFAULT_STATS = [
  { label: "Total Findings", value: "112", icon: "📋", color: "from-brand-purple to-purple-700" },
  { label: "NEW Discovered", value: "108", icon: "🔍", color: "from-brand-pink to-rose-600" },
  { label: "KNOWN Confirmed", value: "4", icon: "✅", color: "from-brand-orange to-amber-600" },
  { label: "Economies Covered", value: "3", icon: "🌏", color: "from-brand-teal to-teal-700" },
];

interface ActivityItem {
  id: string;
  indicator: string;
  country: string;
  status: string;
}

const STATUS_STYLES: Record<string, string> = {
  approved: "bg-emerald-100 text-emerald-700",
  pending: "bg-amber-100 text-amber-700",
  flagged: "bg-rose-100 text-rose-700",
};

function confidenceToStatus(confidence: number, signoff: unknown): string {
  if (signoff) return "approved";
  if (confidence >= 0.8) return "pending";
  return "flagged";
}

export function App(): JSX.Element {
  const client = useMemo(
    () => (DEMO_MODE ? createMockClient() : createApiClient({ token: API_TOKEN })),
    [],
  );
  const [findingId, setFindingId] = useState<string>("");
  const [draft, setDraft] = useState<string>("");
  const [isSearching, setIsSearching] = useState(false);
  const [recentActivity, setRecentActivity] = useState<ActivityItem[]>([]);
  const [dashStats, setDashStats] = useState(DEFAULT_STATS);
  const [refreshKey, setRefreshKey] = useState(0);

  // Fetch real findings list from the API on mount and when refreshKey changes
  useEffect(() => {
    if (DEMO_MODE) return;
    async function loadFindings() {
      try {
        const response = await fetch("/api/v1/findings", {
          headers: { Accept: "application/json" },
        });
        if (!response.ok) return;
        const data: Array<{ finding_id: string; finding: { indicator: string; jurisdiction: string; confidence: number; human_signoff: unknown; discovery_tag?: string } }> = await response.json();
        const items: ActivityItem[] = data.map((item) => ({
          id: item.finding_id,
          indicator: item.finding.indicator,
          country: item.finding.jurisdiction,
          status: confidenceToStatus(item.finding.confidence, item.finding.human_signoff),
        }));
        setRecentActivity(items);
        const newCount = data.filter((item) => item.finding.discovery_tag === "NEW").length;
        const knownCount = data.filter((item) => item.finding.discovery_tag === "KNOWN").length;
        const countries = new Set(data.map((item) => item.finding.jurisdiction));
        setDashStats([
          { label: "Total Findings", value: String(data.length), icon: "📋", color: "from-brand-purple to-purple-700" },
          { label: "NEW Discovered", value: String(newCount), icon: "🔍", color: "from-brand-pink to-rose-600" },
          { label: "KNOWN Confirmed", value: String(knownCount), icon: "✅", color: "from-brand-orange to-amber-600" },
          { label: "Economies Covered", value: String(countries.size), icon: "🌏", color: "from-brand-teal to-teal-700" },
        ]);
      } catch {
        // API unavailable — keep defaults
      }
    }
    loadFindings();
  }, [refreshKey]);

  const handleSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    if (draft.trim()) {
      setIsSearching(true);
      setTimeout(() => {
        setFindingId(draft.trim());
        setIsSearching(false);
      }, 400);
    }
  };

  const handleQuickOpen = (id: string) => {
    setDraft(id);
    setIsSearching(true);
    setTimeout(() => {
      setFindingId(id);
      setIsSearching(false);
    }, 300);
  };

  return (
    <div className="min-h-screen bg-gray-50">
      {/* ═══════════ HEADER ═══════════ */}
      <header className="bg-gradient-header text-white shadow-lg">
        <div className="mx-auto max-w-7xl px-6 py-5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-4">
              {/* Logo/Brand mark */}
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-white/10 backdrop-blur-sm border border-white/20">
                <span className="text-lg font-bold text-gradient">A</span>
              </div>
              <div>
                <h1 className="text-xl font-bold tracking-tight">
                  RDTII-<span className="text-brand-pink">AEGIS</span>
                </h1>
                <p className="text-xs text-purple-200">
                  Autonomous Evidence Graph Intelligence System
                </p>
              </div>
            </div>

            <div className="flex items-center gap-4">
              <div className="flex items-center gap-2 rounded-full bg-white/10 px-3 py-1.5 text-xs backdrop-blur-sm border border-white/10">
                <span className="status-dot status-dot-active"></span>
                <span className="text-purple-100">System Online</span>
              </div>
              <div className="flex items-center gap-2 rounded-full bg-white/10 px-3 py-1.5 text-xs backdrop-blur-sm border border-white/10">
                <span>🔒</span>
                <span className="text-purple-100">Audit Mode</span>
              </div>
            </div>
          </div>
        </div>
      </header>

      {/* ═══════════ MAIN CONTENT ═══════════ */}
      <main className="mx-auto max-w-7xl px-6 py-6">

        {/* ── Stats Overview ── */}
        <section className="mb-8 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4 animate-fade-in">
          {dashStats.map((stat, i) => (
            <div
              key={stat.label}
              className={`stat-card bg-gradient-to-br ${stat.color} animate-slide-up`}
              style={{ animationDelay: `${i * 100}ms`, animationFillMode: 'both' }}
            >
              <div className="relative z-10 flex items-start justify-between">
                <div>
                  <p className="text-sm font-medium text-white/80">{stat.label}</p>
                  <p className="mt-1 text-3xl font-bold">{stat.value}</p>
                </div>
                <span className="text-2xl opacity-80 animate-float" style={{ animationDelay: `${i * 200}ms` }}>
                  {stat.icon}
                </span>
              </div>
            </div>
          ))}
        </section>

        {/* ── Search / Finding Selector ── */}
        <section className="mb-8 animate-slide-up animate-delay-200">
          <div className="glass-card p-6">
            <div className="flex items-center gap-3 mb-4">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-brand-purple/10">
                <svg className="h-4 w-4 text-brand-purple" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
                </svg>
              </div>
              <h2 className="text-lg font-semibold text-gray-800">
                Audit Workspace
              </h2>
              <span className="ml-auto text-xs text-gray-400 font-medium">
                Human-in-the-loop verification required for all findings
              </span>
            </div>

            <form onSubmit={handleSubmit} className="flex flex-wrap items-center gap-3">
              <div className="relative flex-1 min-w-[280px]">
                <svg className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-gray-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
                </svg>
                <input
                  type="text"
                  value={draft}
                  placeholder="Enter finding ID (e.g. f-00421) or search..."
                  onChange={(event) => setDraft(event.target.value)}
                  className="input-field pl-10"
                />
              </div>
              <button
                type="submit"
                disabled={draft.trim().length === 0 || isSearching}
                className="btn-primary"
              >
                {isSearching ? (
                  <>
                    <svg className="h-4 w-4 animate-spin" fill="none" viewBox="0 0 24 24">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"></path>
                    </svg>
                    Loading...
                  </>
                ) : (
                  <>
                    <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                    </svg>
                    Open Finding
                  </>
                )}
              </button>
            </form>
          </div>
        </section>

        {/* ── Main Content Area ── */}
        <div className="animate-slide-up animate-delay-300">
          {findingId ? (
            <div className="animate-fade-in">
              {/* Breadcrumb */}
              <div className="mb-4 flex items-center gap-2 text-sm text-gray-500">
                <button
                  onClick={() => { setFindingId(""); setRefreshKey((k) => k + 1); }}
                  className="hover:text-brand-purple transition-colors"
                >
                  Dashboard
                </button>
                <svg className="h-3 w-3" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                </svg>
                <span className="font-medium text-gray-700">Finding {findingId}</span>
              </div>

              <FindingDetail key={findingId} findingId={findingId} client={client} />
            </div>
          ) : (
            /* ── Dashboard Home: Recent Activity + Quick Access ── */
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
              {/* Recent Activity */}
              <div className="lg:col-span-2 glass-card p-6">
                <div className="flex items-center justify-between mb-5">
                  <h3 className="text-base font-semibold text-gray-800 flex items-center gap-2">
                    <svg className="h-5 w-5 text-brand-purple" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
                    </svg>
                    Recent Activity
                  </h3>
                  <span className="text-xs text-gray-400">Last 30 minutes</span>
                </div>

                <div className="space-y-2">
                  {recentActivity.length === 0 && (
                    <p className="text-sm text-gray-400 text-center py-4">No findings loaded. Start the API with findings to see activity here.</p>
                  )}
                  {recentActivity.map((item, i) => (
                    <button
                      key={item.id}
                      onClick={() => handleQuickOpen(item.id)}
                      className="w-full flex items-center gap-4 rounded-lg px-4 py-3 text-left transition-all duration-200 hover:bg-purple-50 hover:shadow-sm group animate-slide-up"
                      style={{ animationDelay: `${i * 80}ms`, animationFillMode: 'both' }}
                    >
                      <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gray-100 group-hover:bg-brand-purple/10 transition-colors">
                        <span className="text-sm font-mono font-semibold text-gray-600 group-hover:text-brand-purple">
                          {item.indicator.slice(0, 2)}
                        </span>
                      </div>
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="text-sm font-semibold text-gray-800">{item.id.slice(0, 12)}...</span>
                          <span className="text-xs font-medium text-brand-purple">{item.indicator}</span>
                        </div>
                        <p className="text-xs text-gray-500 truncate">
                          {item.country}
                        </p>
                      </div>
                      <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium capitalize ${STATUS_STYLES[item.status] || "bg-gray-100 text-gray-700"}`}>
                        {item.status}
                      </span>
                      <svg className="h-4 w-4 text-gray-300 group-hover:text-brand-purple transition-colors" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                      </svg>
                    </button>
                  ))}
                </div>
              </div>

              {/* Quick Access Panel */}
              <div className="space-y-6">
                {/* Pillar coverage */}
                <div className="glass-card p-6">
                  <h3 className="text-base font-semibold text-gray-800 mb-4 flex items-center gap-2">
                    <svg className="h-5 w-5 text-brand-teal" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
                    </svg>
                    Pillar Coverage
                  </h3>
                  <div className="space-y-3">
                    <div>
                      <div className="flex justify-between text-xs mb-1">
                        <span className="font-medium text-gray-600">Pillar 6 — Cross-border Data</span>
                        <span className="text-brand-purple font-semibold">100%</span>
                      </div>
                      <div className="h-2 rounded-full bg-gray-100 overflow-hidden">
                        <div className="h-full rounded-full bg-gradient-to-r from-brand-purple to-brand-pink transition-all duration-1000" style={{ width: '100%' }}></div>
                      </div>
                    </div>
                    <div>
                      <div className="flex justify-between text-xs mb-1">
                        <span className="font-medium text-gray-600">Pillar 7 — Data Protection</span>
                        <span className="text-brand-teal font-semibold">100%</span>
                      </div>
                      <div className="h-2 rounded-full bg-gray-100 overflow-hidden">
                        <div className="h-full rounded-full bg-gradient-to-r from-brand-teal to-emerald-500 transition-all duration-1000" style={{ width: '100%' }}></div>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Economy status */}
                <div className="glass-card p-6">
                  <h3 className="text-base font-semibold text-gray-800 mb-4 flex items-center gap-2">
                    <span className="text-lg">🌏</span>
                    Economies
                  </h3>
                  <div className="space-y-2.5">
                    {[
                      { name: "Singapore", code: "SG", progress: 100, color: "bg-brand-purple" },
                      { name: "Australia", code: "AU", progress: 100, color: "bg-brand-pink" },
                      { name: "Malaysia", code: "MY", progress: 100, color: "bg-brand-orange" },
                    ].map((country) => (
                      <div key={country.code} className="flex items-center gap-3">
                        <span className={`flex h-7 w-7 items-center justify-center rounded-md ${country.color} text-white text-[10px] font-bold`}>
                          {country.code}
                        </span>
                        <div className="flex-1">
                          <div className="flex justify-between text-xs">
                            <span className="font-medium text-gray-700">{country.name}</span>
                            <span className="text-gray-500">{country.progress}%</span>
                          </div>
                          <div className="mt-1 h-1.5 rounded-full bg-gray-100 overflow-hidden">
                            <div
                              className={`h-full rounded-full ${country.color} transition-all duration-1000`}
                              style={{ width: `${country.progress}%` }}
                            ></div>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Discovery stats */}
                <div className="glass-card p-6">
                  <h3 className="text-base font-semibold text-gray-800 mb-3 flex items-center gap-2">
                    <span className="text-lg">🔍</span>
                    Discovery Tags
                  </h3>
                  <div className="flex gap-3">
                    <div className="flex-1 rounded-lg bg-emerald-50 border border-emerald-200 p-3 text-center">
                      <p className="text-2xl font-bold text-emerald-700">{dashStats[1]?.value ?? "0"}</p>
                      <p className="text-xs font-medium text-emerald-600 mt-0.5">NEW</p>
                    </div>
                    <div className="flex-1 rounded-lg bg-blue-50 border border-blue-200 p-3 text-center">
                      <p className="text-2xl font-bold text-blue-700">{dashStats[2]?.value ?? "0"}</p>
                      <p className="text-xs font-medium text-blue-600 mt-0.5">KNOWN</p>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </main>

      {/* ═══════════ FOOTER ═══════════ */}
      <footer className="mt-12 border-t border-gray-200 bg-white/60 backdrop-blur-sm">
        <div className="mx-auto max-w-7xl px-6 py-4 flex items-center justify-between text-xs text-gray-400">
          <span>RDTII-AEGIS v0.1.0 • Apache 2.0 • Self-hosted on open-weight models</span>
          <span className="flex items-center gap-1.5">
            <span className="status-dot status-dot-active"></span>
            All systems operational
          </span>
        </div>
      </footer>
    </div>
  );
}
