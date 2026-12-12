
"""Extract and validate metadata from Markdown documents."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.llm.llm_factory import create_llm


Product = Literal["Select POS", "Select ERP"]

Scope = Literal[
    "company",
    "product",
    "comparison",
    "general",
]

KnowledgeType = Literal[
    "faq",
    "product_knowledge",
    "company_profile",
    "product_comparison",
    "other",
]

Language = Literal["ar", "en", "mixed"]


class DocumentMetadata(BaseModel):
    """Validated metadata extracted from a Markdown document."""

    model_config = ConfigDict(extra="forbid")

    products: list[Product] = Field(
        description=(
            "Products discussed in the document. "
            "Use an empty list if no product applies."
        )
    )

    scope: Scope = Field(
        description=(
            "The document's main scope: company, product, comparison, "
            "or general."
        )
    )

    knowledge_type: KnowledgeType = Field(
        description="The primary type of knowledge in the document."
    )

    language: Language = Field(
        description="The document language: Arabic, English, or mixed."
    )

    @model_validator(mode="after")
    def validate_scope_and_products(self):
        if self.scope == "comparison" and len(self.products) < 2:
            raise ValueError(
                "Comparison documents must identify at least two products."
            )

        if self.scope == "product" and len(self.products) != 1:
            raise ValueError(
                "Product-scope documents must identify exactly one product."
            )

        return self


METADATA_PROMPT_VERSION = "1.0"

METADATA_PROMPT = """
You are a document metadata classifier for a sales RAG system.

Analyze the Markdown document provided below and return metadata
matching the supplied Pydantic schema.

STRICT RULES:

1. Use only evidence found in the document.
   Never invent product capabilities, facts, or classifications.

2. Valid products are exactly:
   - Select POS
   - Select ERP

3. Select Code is the company, NOT a product.

4. Choose scope according to the document's PRIMARY PURPOSE, not merely
   the presence of a topic or a comparison section.

   - company: The document primarily describes Select Code as a company.
     Products may be mentioned or described briefly.

   - product: The document primarily describes exactly one product.
     A brief mention of another product, including a short comparison
     section, does NOT change the document scope to comparison.
     Set products to the primary product only, unless another product
     is discussed as a substantial, independent subject.

   - comparison: The document's primary purpose is to compare Select POS
     and Select ERP. The comparison must be a substantial focus of the
     document, not merely a short heading, paragraph, or bullet list
     inside a product-focused document.
     Include both products.

   - general: The document does not primarily focus on the company,
     one product, or a substantial comparison.

   To determine the primary purpose:
   - Consider the whole document.
   - Consider how much content is devoted to each subject.
   - Do not let a single heading or a brief section override the
     purpose of the rest of the document.

5. Choose knowledge_type:
   - faq: primarily questions and answers.
   - product_knowledge: product features, workflows, or capabilities.
   - company_profile: company profile and company information.
   - product_comparison: explicit comparison between products.
   - other: none of the above clearly applies.

6. Choose language based on the predominant natural language of the document.

   - ar: The main explanatory text is predominantly Arabic.
     English product names, acronyms, technical terms, table labels,
     or occasional English phrases do NOT make the document mixed.

   - en: The main explanatory text is predominantly English.
     Arabic product names or occasional Arabic phrases do NOT make
     the document mixed.

   - mixed: Arabic and English are both used substantially in the
     main explanatory text, with neither being merely occasional
     terminology or isolated phrases.

   Classify the language of the actual content, not just its headings,
   product names, acronyms, or technical vocabulary.
7. Classify the whole document, not just its first paragraph or title.
   Headings are useful evidence, but read the content too.

8. If a product is mentioned only as incidental context,
   do not automatically classify the document as product-specific.

9. Return only the structured fields required by the schema.

DOCUMENT CONTENT:
-----------------
{content}
-----------------
"""


class MetadataEnricher:
    """Use the shared LLM to extract validated document metadata."""

    def __init__(self) -> None:
        self.llm = create_llm()

        self.structured_llm = self.llm.with_structured_output(
            DocumentMetadata,
            method="function_calling",
        )

    def enrich(self, content: str) -> dict[str, Any]:
        """Extract metadata from one document's cleaned content."""

        if not isinstance(content, str):
            raise TypeError("content must be a string")

        if not content.strip():
            raise ValueError("content must not be empty")

        prompt = METADATA_PROMPT.format(
            content=content.strip()
        )

        result = self.structured_llm.invoke(prompt)

        if not isinstance(result, DocumentMetadata):
            raise TypeError(
                "The LLM did not return a DocumentMetadata object."
            )

        metadata = result.model_dump()
        metadata["prompt_version"] = METADATA_PROMPT_VERSION

        return metadata


