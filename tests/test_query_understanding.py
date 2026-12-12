# -*- coding: utf-8 -*-
"""Comprehensive test suite for the Select Code Query Understanding layer.

Tests:
1. Schema invariants, validators, and serialization (UnderstandingResult, SubQuery)
2. Deterministic rule-based engine (Arabic normalization, boundary checks, product/greeting/handoff detection)
3. Orchestrator pipeline, LLM mocking, follow-up rewriting, compound decomposition, and guardrail fallbacks
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from pydantic import ValidationError

from src.query_understanding.schemas import (
    UnderstandingResult,
    SubQuery,
    LLMQueryAnalysis,
    IntentName,
    DomainName,
    ProductName,
)
from src.query_understanding.rules import (
    analyze_with_rules,
    detect_products,
    normalize_for_rules,
    contains_any,
)
from src.query_understanding.orchestrator import (
    QueryUnderstandingOrchestrator,
    QueryAnalysisOutput,
    RewriteOutput,
    DecompositionOutput,
    understand_query,
    reset_default_orchestrator,
)


# ==============================================================================
# 1. SCHEMA & INVARIANT TESTS
# ==============================================================================

class TestSchemaInvariants:
    """Tests Pydantic validation rules and invariants in UnderstandingResult."""

    def test_valid_understanding_result(self):
        result = UnderstandingResult(
            original_query="هل الـ POS بيشتغل أوفلاين؟",
            normalized_query="هل الـ POS بيشتغل بدون انترنت؟",
            intent="ask_information",
            secondary_intents=[],
            domain="product_capability",
            products=["Select POS"],
            topics=["offline_mode"],
            query_type="single",
            ambiguity_type="none",
            confidence=0.95,
            needs_clarification=False,
            understanding_method="rules_and_llm",
            next_action="rag",
            requires_retrieval=True,
        )
        assert result.original_query == "هل الـ POS بيشتغل أوفلاين؟"
        assert result.products == ["Select POS"]
        assert result.next_action == "rag"
        assert result.requires_retrieval is True

    def test_unknown_intent_must_require_clarification(self):
        # When intent is 'unknown', needs_clarification must be True
        with pytest.raises(ValidationError) as exc_info:
            UnderstandingResult(
                original_query="أي كلام غير مفهوم",
                normalized_query="أي كلام غير مفهوم",
                intent="unknown",
                secondary_intents=[],
                domain="unknown",
                products=[],
                topics=[],
                query_type="single",
                ambiguity_type="unclear_intent",
                confidence=0.0,
                needs_clarification=False,  # Invalid: unknown intent cannot have False
                understanding_method="llm",
                next_action="clarify",
            )
        assert "needs_clarification must be True when intent is 'unknown'" in str(exc_info.value)

    def test_clarification_must_have_clarification_question(self):
        with pytest.raises(ValidationError) as exc_info:
            UnderstandingResult(
                original_query="سؤال غامض",
                normalized_query="سؤال غامض",
                intent="ask_information",
                domain="unknown",
                query_type="single",
                ambiguity_type="missing_information",
                confidence=0.4,
                needs_clarification=True,
                clarification_question=None,  # Invalid: must provide question
                understanding_method="llm",
                next_action="clarify",
            )
        assert "clarification_question is required when needs_clarification is True" in str(exc_info.value)

    def test_compound_query_requires_at_least_two_subqueries(self):
        with pytest.raises(ValidationError) as exc_info:
            UnderstandingResult(
                original_query="سؤالين في واحد",
                normalized_query="سؤالين في واحد",
                intent="ask_information",
                domain="product_capability",
                query_type="compound",
                ambiguity_type="none",
                confidence=0.9,
                needs_clarification=False,
                sub_queries=[  # Invalid: compound needs at least 2
                    SubQuery(
                        query="سؤال واحد بس",
                        intent="ask_information",
                        domain="product_capability",
                        products=["Select POS"],
                    )
                ],
                understanding_method="rules_and_llm",
                next_action="decompose",
            )
        assert "query_type 'compound' requires at least two sub_queries" in str(exc_info.value)

    def test_clarify_next_action_consistency(self):
        with pytest.raises(ValidationError) as exc_info:
            UnderstandingResult(
                original_query="رسالة تحتاج توضيح",
                normalized_query="رسالة تحتاج توضيح",
                intent="unknown",
                domain="unknown",
                query_type="single",
                ambiguity_type="unclear_intent",
                confidence=0.0,
                needs_clarification=True,
                clarification_question="ممكن توضح؟",
                understanding_method="fallback",
                next_action="rag",  # Invalid: needs_clarification=True requires next_action='clarify'
            )
        assert "next_action must be 'clarify' when needs_clarification is True" in str(exc_info.value)

    def test_requires_retrieval_consistency(self):
        with pytest.raises(ValidationError) as exc_info:
            UnderstandingResult(
                original_query="السلام عليكم",
                normalized_query="السلام عليكم",
                intent="greeting",
                domain="unknown",
                query_type="single",
                ambiguity_type="none",
                confidence=1.0,
                needs_clarification=False,
                understanding_method="rules",
                next_action="greeting",
                requires_retrieval=True,  # Invalid: greetings cannot require retrieval
            )
        assert "requires_retrieval cannot be True when next_action is 'greeting'" in str(exc_info.value)

    def test_subquery_model(self):
        sq = SubQuery(
            query="هل الـ POS يدعم الفاتورة الإلكترونية؟",
            intent="ask_information",
            domain="product_capability",
            products=["Select POS"],
            topics=["e_invoicing"],
            requires_retrieval=True,
        )
        assert sq.query == "هل الـ POS يدعم الفاتورة الإلكترونية؟"
        assert sq.products == ["Select POS"]
        assert sq.requires_retrieval is True


# ==============================================================================
# 2. RULE ENGINE & NORMALIZATION TESTS
# ==============================================================================

class TestRuleEngine:
    """Tests the deterministic rule engine: normalization, word boundaries, products, greetings, handoff."""

    def test_normalization_removes_diacritics_and_tatweel(self):
        raw = "سَــلَامٌ عَلَيْكُمْ"
        normalized = normalize_for_rules(raw)
        assert "سلام عليكم" in normalized
        assert "َ" not in normalized
        assert "ـ" not in normalized

    def test_word_boundary_detection(self):
        # English words: exact boundaries
        assert contains_any("pos", ["pos"]) is True
        assert contains_any("i want pos machine", ["pos"]) is True
        assert contains_any("positioning", ["pos"]) is False
        assert contains_any("possession", ["pos"]) is False

        assert contains_any("erp system", ["erp"]) is True
        assert contains_any("derp", ["erp"]) is False

    def test_detect_products_single_and_multiple(self):
        # Single Select POS (English & Arabic variants)
        assert detect_products("هل الـ POS بيشتغل بدون نت؟") == ["Select POS"]
        assert detect_products("بكام كاشير سيلكت؟") == ["Select POS"]
        assert detect_products("عايز اشتري سيليكت بي او اس") == ["Select POS"]

        # Single Select ERP
        assert detect_products("ايه مميزات نظام اي ار بي؟") == ["Select ERP"]
        assert detect_products("برنامج ال erp بتاعكم") == ["Select ERP"]

        # Multiple products (Comparison)
        multi = detect_products("ايه الفرق بين Select POS و Select ERP؟")
        assert "Select POS" in multi
        assert "Select ERP" in multi

    def test_detect_products_no_false_positives(self):
        assert detect_products("السلام عليكم ورحمه الله") == []
        assert detect_products("ازيك يا فندم") == []
        assert detect_products("the disposition was approved") == []
        assert detect_products("heroic deed") == []

    def test_pure_greetings_rule(self):
        greetings = [
            "السلام عليكم",
            "صباح الخير",
            "مساء الخير يا فندم",
            "مرحبا",
            "أهلا وسهلا",
            "هاي",
        ]
        for g in greetings:
            match = analyze_with_rules(g)
            assert match.matched is True, f"Failed to match pure greeting: {g}"
            assert match.intent == "greeting"
            assert match.next_action == "greeting"
            assert match.should_use_llm is False
            assert "pure_greeting" in match.matched_rules

    def test_leading_greeting_with_question_rule(self):
        query = "السلام عليكم، هل الـ POS بيشتغل بدون إنترنت؟"
        match = analyze_with_rules(query)
        assert match.matched is True
        assert "greeting" in match.secondary_intents
        assert "Select POS" in match.products
        assert match.should_use_llm is True
        assert "leading_greeting" in match.matched_rules

    def test_explicit_handoff_rule(self):
        queries = [
            "عايز أكلم خدمة العملاء",
            "حولني لموظف بشري لو سمحت",
            "ممكن اكلم حد من الدعم الفني",
            "اريد التحدث مع خدمة العملاء",
        ]
        for q in queries:
            match = analyze_with_rules(q)
            assert match.matched is True, f"Failed handoff detection for: {q}"
            assert match.intent == "handoff_request"
            assert match.next_action == "handoff"
            assert "explicit_handoff" in match.matched_rules

    def test_empty_and_punctuation_rule(self):
        for q in ["", "   ", "???", "... !"]:
            match = analyze_with_rules(q)
            assert match.matched is True
            assert match.intent == "unknown"
            assert match.needs_clarification is True
            assert match.ambiguity_type == "missing_information"
            assert match.next_action == "clarify"


# ==============================================================================
# 3. ORCHESTRATOR & END-TO-END PIPELINE TESTS
# ==============================================================================

class TestOrchestratorPipeline:
    """Tests QueryUnderstandingOrchestrator integration, LLM mocking, fallbacks, and guardrails."""

    def setup_method(self):
        reset_default_orchestrator()
        self.orchestrator = QueryUnderstandingOrchestrator()

    def test_empty_query_fast_path(self):
        res = self.orchestrator.understand("")
        assert res.intent == "unknown"
        assert res.needs_clarification is True
        assert res.next_action == "clarify"
        assert res.requires_retrieval is False
        assert "empty_input_handled" in res.guardrail_flags

    def test_pure_greeting_fast_path_no_llm(self):
        # Must not invoke LLM chain for pure greeting
        with patch.object(self.orchestrator, "_get_analysis_chain") as mock_chain:
            res = self.orchestrator.understand("السلام عليكم")
            assert mock_chain.call_count == 0
            assert res.intent == "greeting"
            assert res.understanding_method == "rules"
            assert res.next_action == "greeting"
            assert res.requires_retrieval is False
            assert "pure_greeting_handled" in res.guardrail_flags

    def test_single_product_query_understanding(self):
        # Mock LLM analysis output
        mock_output = QueryAnalysisOutput(
            intent="ask_information",
            secondary_intents=[],
            domain="product_capability",
            products=["Select POS"],
            topics=["offline_mode"],
            query_type="single",
            ambiguity_type="none",
            confidence=0.92,
            needs_clarification=False,
            clarification_question=None,
        )

        with patch.object(self.orchestrator, "_analyze_query", return_value=mock_output):
            res = self.orchestrator.understand("هل الـ POS بيشتغل بدون إنترنت؟")
            assert res.intent == "ask_information"
            assert res.domain == "product_capability"
            assert res.products == ["Select POS"]
            assert res.query_type == "single"
            assert res.requires_retrieval is True
            assert res.next_action == "rag"
            assert "retrieval_policy_applied" in res.guardrail_flags

    def test_pricing_objection_query(self):
        mock_output = QueryAnalysisOutput(
            intent="objection",
            secondary_intents=[],
            domain="pricing",
            products=[],
            topics=["expensive"],
            query_type="single",
            ambiguity_type="none",
            confidence=0.88,
            needs_clarification=False,
            clarification_question=None,
        )

        with patch.object(self.orchestrator, "_analyze_query", return_value=mock_output):
            res = self.orchestrator.understand("النظام غالي جداً")
            assert res.intent == "objection"
            assert res.domain == "pricing"
            assert res.next_action == "objection"
            assert res.requires_retrieval is True

    def test_faq_company_services_query(self):
        mock_output = QueryAnalysisOutput(
            intent="ask_information",
            secondary_intents=[],
            domain="company_services",
            products=[],
            topics=["services"],
            query_type="single",
            ambiguity_type="none",
            confidence=0.9,
            needs_clarification=False,
            clarification_question=None,
        )

        with patch.object(self.orchestrator, "_analyze_query", return_value=mock_output):
            res = self.orchestrator.understand("ايه الخدمات اللي بتقدمها الشركة؟")
            assert res.intent == "ask_information"
            assert res.domain == "company_services"
            assert res.next_action == "faq"
            assert res.requires_retrieval is True

    def test_out_of_scope_query(self):
        mock_output = QueryAnalysisOutput(
            intent="out_of_scope",
            secondary_intents=[],
            domain="unknown",
            products=[],
            topics=["weather"],
            query_type="single",
            ambiguity_type="none",
            confidence=0.98,
            needs_clarification=False,
            clarification_question=None,
        )

        with patch.object(self.orchestrator, "_analyze_query", return_value=mock_output):
            res = self.orchestrator.understand("الطقس عامل ايه النهاردة؟")
            assert res.intent == "out_of_scope"
            assert res.next_action == "out_of_scope"
            assert res.requires_retrieval is False

    def test_explicit_handoff_preserved_even_with_question(self):
        # Customer asks pricing question AND requests human agent
        mock_output = QueryAnalysisOutput(
            intent="ask_information",
            secondary_intents=[],
            domain="pricing",
            products=["Select POS"],
            topics=["price"],
            query_type="single",
            ambiguity_type="none",
            confidence=0.85,
            needs_clarification=False,
            clarification_question=None,
        )

        query = "بكام الـ POS وعايز أكلم خدمة العملاء لو سمحت"
        with patch.object(self.orchestrator, "_analyze_query", return_value=mock_output):
            res = self.orchestrator.understand(query)
            # Must preserve handoff
            assert res.intent == "handoff_request"
            assert res.next_action == "handoff"
            assert "ask_information" in res.secondary_intents
            assert "explicit_handoff_preserved" in res.guardrail_flags

    def test_follow_up_with_context_rewriting(self):
        # Message is follow up: "طب وبكام؟"
        context = {
            "history": [
                {"role": "user", "content": "هل عندكم برنامج كاشير؟"},
                {"role": "assistant", "content": "نعم، نقدم Select POS لإدارة نقاط البيع والكاشير."},
            ]
        }

        mock_analysis_initial = QueryAnalysisOutput(
            intent="ask_information",
            secondary_intents=[],
            domain="pricing",
            products=[],
            topics=["price"],
            query_type="follow_up",
            ambiguity_type="none",
            confidence=0.75,
            needs_clarification=False,
            clarification_question=None,
        )

        mock_analysis_rewritten = QueryAnalysisOutput(
            intent="ask_information",
            secondary_intents=[],
            domain="pricing",
            products=["Select POS"],
            topics=["price"],
            query_type="single",
            ambiguity_type="none",
            confidence=0.92,
            needs_clarification=False,
            clarification_question=None,
        )

        with patch.object(self.orchestrator, "_analyze_query", side_effect=[mock_analysis_initial, mock_analysis_rewritten]):
            with patch.object(self.orchestrator, "_rewrite_query", return_value="بكام نظام Select POS؟"):
                res = self.orchestrator.understand("طب وبكام؟", conversation_context=context)
                assert res.query_type == "follow_up"
                assert res.rewritten_query == "بكام نظام Select POS؟"
                assert res.products == ["Select POS"]
                assert res.intent == "ask_information"
                assert res.next_action == "rag"
                assert "follow_up_rewrite_applied" in res.guardrail_flags

    def test_follow_up_without_context_requests_clarification(self):
        mock_output = QueryAnalysisOutput(
            intent="ask_information",
            secondary_intents=[],
            domain="pricing",
            products=[],
            topics=[],
            query_type="follow_up",
            ambiguity_type="none",
            confidence=0.7,
            needs_clarification=False,
            clarification_question=None,
        )

        with patch.object(self.orchestrator, "_analyze_query", return_value=mock_output):
            res = self.orchestrator.understand("طب وبكام؟", conversation_context=None)
            assert res.needs_clarification is True
            assert res.ambiguity_type == "unclear_reference"
            assert res.next_action == "clarify"
            assert res.clarification_question is not None

    def test_compound_query_decomposition_success(self):
        mock_output = QueryAnalysisOutput(
            intent="ask_information",
            secondary_intents=["ask_information"],
            domain="product_capability",
            products=["Select POS", "Select ERP"],
            topics=["features", "pricing"],
            query_type="compound",
            ambiguity_type="none",
            confidence=0.9,
            needs_clarification=False,
            clarification_question=None,
        )

        sub_queries = [
            SubQuery(
                query="هل Select POS بيشتغل بدون نت؟",
                intent="ask_information",
                domain="product_capability",
                products=["Select POS"],
                topics=["offline"],
                requires_retrieval=True,
            ),
            SubQuery(
                query="سعر Select ERP كام؟",
                intent="ask_information",
                domain="pricing",
                products=["Select ERP"],
                topics=["pricing"],
                requires_retrieval=True,
            ),
        ]

        with patch.object(self.orchestrator, "_analyze_query", return_value=mock_output):
            with patch.object(self.orchestrator, "_decompose_query", return_value=sub_queries):
                res = self.orchestrator.understand("هل الـ POS بيشتغل بدون نت وبكام الـ ERP؟")
                assert res.query_type == "compound"
                assert len(res.sub_queries) == 2
                assert res.next_action == "decompose"
                assert res.sub_queries[0].products == ["Select POS"]
                assert res.sub_queries[1].products == ["Select ERP"]

    def test_compound_query_decomposition_failure_safely_falls_back(self):
        # If decomposition crashes or fails, do NOT crash the customer request
        mock_output = QueryAnalysisOutput(
            intent="ask_information",
            secondary_intents=[],
            domain="product_capability",
            products=["Select POS"],
            topics=["features"],
            query_type="compound",
            ambiguity_type="none",
            confidence=0.85,
            needs_clarification=False,
            clarification_question=None,
        )

        with patch.object(self.orchestrator, "_analyze_query", return_value=mock_output):
            with patch.object(self.orchestrator, "_decompose_query", side_effect=Exception("LLM timeout")):
                res = self.orchestrator.understand("عايز اعرف تفاصيل النظام وهل ينفع للسوبر ماركت")
                # Confident query falls back to single query safely
                assert res.query_type == "single"
                assert res.needs_clarification is False
                assert res.next_action == "rag"
                assert "compound_decomposition_fallback" in res.guardrail_flags

    def test_llm_failure_with_rule_match_uses_rule_fallback(self):
        # If LLM raises exception, but rules matched (e.g. leading greeting + products)
        with patch.object(self.orchestrator, "_analyze_query", side_effect=RuntimeError("API down")):
            res = self.orchestrator.understand("صباح الخير، محتاج كاشير سيلكت")
            assert res.understanding_method in ("rules", "rules_fallback")
            assert res.products == ["Select POS"]
            assert "greeting" in res.secondary_intents
            # Since intent is unknown without LLM, invariant requires clarification rather than guessing
            assert res.intent == "unknown"
            assert res.needs_clarification is True
            assert res.next_action == "clarify"

    def test_llm_failure_with_no_rules_uses_clean_fallback(self):
        # If LLM raises exception and no rules matched
        with patch.object(self.orchestrator, "_analyze_query", side_effect=RuntimeError("API down")):
            res = self.orchestrator.understand("كلام مجهول غير مفهوم إطلاقاً")
            assert res.understanding_method == "fallback"
            assert res.intent == "unknown"
            assert res.needs_clarification is True
            assert res.next_action == "clarify"
            assert res.clarification_question is not None

    def test_deterministic_retrieval_policy_table(self):
        # Comprehensive retrieval policy verification
        policy = self.orchestrator._requires_retrieval

        # Clarification -> False
        assert policy("ask_information", "pricing", needs_clarification=True) is False

        # Non-retrieval intents
        assert policy("greeting", "unknown") is False
        assert policy("general_conversation", "unknown") is False
        assert policy("out_of_scope", "unknown") is False
        assert policy("handoff_request", "unknown") is False
        assert policy("unknown", "unknown") is False

        # Knowledge domains -> True
        for domain in [
            "pricing", "product_capability", "business_use_case",
            "product_information", "company_information", "company_services",
            "support_policy", "maintenance_policy", "training",
            "integration", "data_migration"
        ]:
            assert policy("ask_information", domain) is True, f"Failed for domain {domain}"

        # Lead qualification without knowledge retrieval -> False
        assert policy("purchase_intent", "purchasing") is False
        assert policy("demo_request", "purchasing") is False
