"""
The shape we ask the LLM to fill in. Passing this schema's JSON Schema
straight to Ollama's `format` parameter forces the model's output to
conform to it - no fragile "please respond with JSON" prompting and
hoping, no free-text parsing of the reply.
"""

from pydantic import BaseModel, Field, field_validator

from app.services.total_check_service import to_amount


def _blank_means_default(cls, value, info):
    """A model told to "leave it null" does so for number fields too. One
    null used to fail validation and throw the whole reading away."""
    return cls.model_fields[info.field_name].get_default(call_default_factory=True) if value is None else value


class LLMExtractedItem(BaseModel):
    description: str
    quantity: float = 1
    unit_price: float = 0

    _blanks = field_validator("quantity", "unit_price", mode="before")(_blank_means_default)


class LLMExtractedInvoice(BaseModel):
    vendor_name: str | None = Field(default=None, description="The vendor/seller's business name issuing this invoice - not the buyer's name")
    vendor_address: str | None = Field(default=None, description="The vendor's own mailing address, if printed on the invoice - not the buyer's address")
    vendor_tax_id: str | None = Field(default=None, description="The vendor's Tax ID, EIN, VAT number, or business license number, if printed on the invoice")
    invoice_number: str | None = Field(default=None, description="The invoice's own reference number")
    invoice_date: str | None = Field(default=None, description="ISO format YYYY-MM-DD")
    due_date: str | None = Field(default=None, description="ISO format YYYY-MM-DD")
    currency: str = "USD"
    tax: float = 0
    discount: float = 0
    line_items: list[LLMExtractedItem] = Field(default_factory=list)
    total: float | None = Field(default=None, description="The invoice's grand total (after tax and discount, before any payments), copied exactly as printed - never calculated. Null if the document prints none")

    _blanks = field_validator("currency", "tax", "discount", "line_items", mode="before")(_blank_means_default)

    @field_validator("total", mode="before")
    @classmethod
    def _unreadable_total_is_no_total(cls, value):
        """Only used to check the other amounts, so a bad one must never cost the whole reading."""
        amount = to_amount(value)
        return float(amount) if amount is not None else None

    @field_validator("discount")
    @classmethod
    def _discount_is_an_amount(cls, value: float) -> float:
        """Invoices print "Discount: -106.21" and the model copies the minus
        sign. The app subtracts discounts, so that would ADD it to the bill."""
        return abs(value)
