"""Estado global da aplicação."""

from datetime import date, timedelta
import numpy as np

from config.settings import TAXA_LIVRE_RISCO_GLOBAL
try:
    from config.settings import LOTE_PADRAO_OPCOES
except Exception:
    LOTE_PADRAO_OPCOES = 100
from core.financial_engine import FinancialEngine
from core.market_data import BrapiClient

class AppState:
    """Armazena toda configuração e dados entre abas."""

    # ── Constante global de taxa livre de risco (usada em TODAS as abas) ──
    # Referencia a constante global do módulo para garantir consistência
    TAXA_LIVRE_RISCO_DEFAULT: float = TAXA_LIVRE_RISCO_GLOBAL   # 14.4% a.a.

    def __init__(self):
        # Configuração
        self.caixa_total: float = 100_000.0
        self.pct_caixa: float   = 0.85
        self.ticker: str        = ""
        self.usar_derivativo: bool = False
        self.data_base: date    = date.today()
        self.data_hoje: date    = date.today()
        self.data_venc: date    = date.today() + timedelta(days=252)
        self.taxa_prefixada: float = self.TAXA_LIVRE_RISCO_DEFAULT

        # Dados do ativo (brapi)
        self.spot: float        = 0.0
        self.prices: np.ndarray = np.array([])
        self.prices_hist: list  = []    # lista raw {"date": ts, "close": float} para busca por data
        self.spot_inicio: float = 0.0   # S0 usado em BS/MC/LSM
        self.spot_inicio_fonte: str = "não carregado"
        self.spot_inicio_data = None
        self.spot_inicio_status: str = "not_loaded"
        self.temporal_alerts: list = []
        self.asset_info: dict   = {}
        self.vol_ewma: float    = 0.0
        self.vol_hv21: float    = 0.0
        self.jpm_vols: dict     = {}

        # CDI — default 14.50% a.a. (valor de mercado mai/2026)
        _CDI_DEFAULT = 0.1450
        self.cdi_aa: float      = _CDI_DEFAULT
        self.cdi_diario: float  = BrapiClient.cdi_diario_from_anual(_CDI_DEFAULT)
        self.cdi_mensal: float  = BrapiClient.cdi_mensal_from_anual(_CDI_DEFAULT)

        # IPCA — default 0.67% am / ~4.86% a.a. (IBGE mai/2026)
        self.ipca_mensal: float = 0.0067
        self.ipca_aa: float     = 0.0486

        # Pernas de opções
        self.legs: list         = []

        # Execução real em opções: contratos negociados em lotes.
        # qty de cada perna representa quantidade de lotes por estrutura.
        self.lote_opcoes: int = int(LOTE_PADRAO_OPCOES)

        # Feriados B3 (calendário oficial)
        self.feriados_b3: set   = set()

        # Parâmetros Lagrange 3 nós
        # skew = 0 por padrão → smile plano (conservador)
        self.lag_vol_atm: float  = 0.25
        self.lag_skew_otm: float = 0.0   # 0% OTM = ATM (padrão conservador)
        self.lag_skew_itm: float = 0.0   # 0% ITM = ATM (padrão conservador)

        # Lagrange automático (gerado a partir do MC)
        self.lagrange_auto_ready: bool = False
        self.lagrange_auto_nodes_k: np.ndarray = None  # 3 nós K (P10, P50, P90)
        self.lagrange_auto_nodes_v: np.ndarray = None  # 3 nós V
        self.lagrange_auto_all_k: np.ndarray = None    # todos os pontos para curva suave
        self.lagrange_auto_all_v: np.ndarray = None    # vols em todos os pontos
        self.lagrange_skew_otm_auto: float = 0.0
        self.lagrange_skew_itm_auto: float = 0.0
        self.lagrange_fonte: str = "Nenhum (configure MC primeiro)"

        # Pontos LSM adicionais (refinamento por perna)
        self.lagrange_lsm_strikes: np.ndarray = None
        self.lagrange_lsm_vols: np.ndarray = None

        # Dados reais de opções do Yahoo Finance
        self.real_options_data: dict = None

        # Resumo executivo gerado
        self.resumo_texto: str  = ""

    @property
    def caixa_alocado_orcado(self) -> float:
        """Parcela originalmente orçada para caixa/prefixado."""
        return self.caixa_total * self.pct_caixa

    @property
    def caixa_derivativo_orcado(self) -> float:
        """Reserva originalmente orçada para derivativos antes de respeitar lotes."""
        return self.caixa_total * (1 - self.pct_caixa)

    @property
    def caixa_alocado(self) -> float:
        """Caixa efetivo: orçamento de caixa + sobra não usada por lote inteiro."""
        return self.alocacao_derivativos_real()["caixa_ajustado"]

    @property
    def caixa_derivativo(self) -> float:
        """Capital efetivamente usado em derivativos respeitando lote e estruturas inteiras."""
        return self.alocacao_derivativos_real()["capital_derivativo_real"]

    @property
    def du(self) -> int:
        return FinancialEngine.du_between(self.data_base, self.data_venc, self.feriados_b3)

    def alocacao_derivativos_real(self) -> dict:
        """Calcula alocação executável em opções por lotes inteiros.

        Premissas:
        - `qty` da perna = quantidade de lotes daquela perna por 1 estrutura.
        - `lote_opcoes` = contratos por lote, padrão 100.
        - compra gera débito; venda gera crédito, mas venda descoberta exige margem.
        - se há custo líquido positivo, compra-se apenas número inteiro de estruturas.
        - sobra do orçamento de derivativos retorna ao caixa.
        """
        lote = int(getattr(self, "lote_opcoes", 100) or 100)
        reserva = float(self.caixa_derivativo_orcado)
        debito = 0.0
        credito = 0.0
        venda_detectada = False
        for leg in self.legs:
            valor = float(leg.get("premio", 0) or 0) * float(leg.get("qty", 0) or 0) * lote
            if leg.get("acao") == "Compra":
                debito += valor
            else:
                credito += valor
                venda_detectada = True
        custo_liquido = debito - credito
        if custo_liquido > 0:
            qtd_estruturas = int(np.floor(reserva / custo_liquido))
            capital_real = qtd_estruturas * custo_liquido
            sobra = max(0.0, reserva - capital_real)
        else:
            # Sem débito líquido não dá para inferir execução real sem motor de margem.
            qtd_estruturas = 0
            capital_real = 0.0
            sobra = reserva
        return {
            "lote": lote,
            "reserva_derivativo_orcada": reserva,
            "caixa_orcado": float(self.caixa_alocado_orcado),
            "debito_por_estrutura": debito,
            "credito_por_estrutura": credito,
            "custo_liquido_por_estrutura": custo_liquido,
            "qtd_estruturas": qtd_estruturas,
            "capital_derivativo_real": capital_real,
            "sobra_derivativo": sobra,
            "caixa_ajustado": float(self.caixa_alocado_orcado) + sobra,
            "premio_liquido_real": (credito - debito) * qtd_estruturas,
            "multiplicador_contratos": lote * qtd_estruturas,
            "venda_detectada": venda_detectada,
            "margem_nao_calculada": venda_detectada,
            "estrutura_executavel": qtd_estruturas > 0,
        }

    def payoff(self, S_range: np.ndarray) -> np.ndarray:
        total = np.zeros_like(S_range, dtype=float)
        aloc = self.alocacao_derivativos_real()
        mult = float(aloc.get("multiplicador_contratos", 0) or 0)
        if mult <= 0:
            return total
        for leg in self.legs:
            K, qty, p = leg["strike"], leg["qty"], leg["premio"]
            sign = 1 if leg["acao"] == "Compra" else -1
            escala = float(qty) * mult
            if leg["tipo"] == "Call":
                total += sign * escala * (np.maximum(S_range - K, 0) - p)
            else:
                total += sign * escala * (np.maximum(K - S_range, 0) - p)
        return total


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS DE UI
# ─────────────────────────────────────────────────────────────────────────────
