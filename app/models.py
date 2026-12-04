from pydantic import AnyHttpUrl, BaseModel, field_validator


class SourceDocument(BaseModel):
    id: str
    url: AnyHttpUrl
    title: str | None = None
    content: str

    @field_validator("id", "content")
    @classmethod
    def require_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value
