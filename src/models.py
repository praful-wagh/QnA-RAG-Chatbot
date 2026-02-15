from typing import List, Literal, Optional
from pydantic import BaseModel, Field

class Ticket(BaseModel):
    """Represents a single extracted feature request, bug, or question."""
    title: str = Field(description="A concise title for the ticket")
    summary: str = Field(description="A brief summary of the issue or request")
    type: Literal["feature", "bug", "change", "question"] = Field(description="The type of request")
    priority: Literal["low", "medium", "high"] = Field(description="Urgency of the request")
    affected_area: List[Literal["frontend", "backend", "billing", "auth", "ai"]] = Field(
        description="List of system components affected"
    )
    confidence: float = Field(description="Confidence score between 0.0 and 1.0")

class RoutedTicket(Ticket):
    """Extends Ticket with routing information."""
    assigned_team: Literal["Engineering", "Product", "Support", "Security"] = Field(
        description="The team responsible for this ticket"
    )
    routing_reasoning: str = Field(description="Explanation for why this team was chosen")

class ExtractionResult(BaseModel):
    """Container for multiple tickets found in a document."""
    tickets: List[RoutedTicket]