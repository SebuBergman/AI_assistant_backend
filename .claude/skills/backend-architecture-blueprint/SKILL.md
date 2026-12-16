---
name: backend-architecture-blueprint
description: Layered backend architecture (API → services → repositories) with dependency injection, repository interfaces, transaction boundaries, domain errors, and test-first development. Use when designing, generating, reviewing, or refactoring non-trivial backend services, primarily in Python (FastAPI, Flask, Django), with mappings for NestJS, Spring Boot, .NET, and Go. Not for scripts, prototypes, or single-endpoint services unless the user asks.
---

# Backend Architecture Blueprint

A layered architecture for backends that need to be maintained, tested, and grown over time. Business logic lives in services, persistence is hidden behind interfaces, and framework code stays at the edges.

The examples use Python with FastAPI, SQLAlchemy (async), and Pydantic v2. See **Other frameworks** for equivalents.

---

## 1. When to apply, and how much

Match the structure to the size of the job. Over-architecting a small service is as much a mistake as under-architecting a large one.

| Situation | What to do |
|---|---|
| Script, prototype, one-off job, single endpoint | Don't apply this skill. Keep it flat and readable. |
| Small app (a few resources, one developer) | **Light tier:** `api/`, `services/`, `repositories/`, `schemas/`, `core/`. Repositories may return ORM models, and services may commit the session directly. Skip `domain/` and the unit of work. |
| New production service, or anything expected to grow | **Full tier:** everything in this document. |
| Existing codebase | **Follow its conventions.** Point out violations of the principles below and suggest incremental improvements, but don't restructure unless the user asks. |

If the user explicitly asks for a different structure, follow the user.

---

## 2. Project layout (full tier)

```text
project/
├── app/
│   ├── main.py                    # App factory: wiring only
│   ├── api/                       # HTTP transport layer
│   │   ├── errors.py              # Domain error → HTTP response mapping
│   │   └── v1/
│   │       ├── router.py
│   │       ├── dependencies.py    # DI providers (Depends)
│   │       └── endpoints/
│   │           └── users.py
│   ├── schemas/                   # API contracts (request/response DTOs)
│   │   └── users.py
│   ├── domain/                    # Entities and domain errors, no dependencies
│   │   ├── user.py
│   │   └── errors.py
│   ├── services/                  # Business logic and use cases
│   │   ├── ports.py               # Interfaces services depend on
│   │   └── user_service.py
│   ├── repositories/              # Persistence implementations of ports
│   │   ├── user_repository.py
│   │   └── unit_of_work.py
│   ├── models/                    # ORM models (persistence shape only)
│   │   └── user.py
│   ├── clients/                   # Wrappers for external APIs (email, payments…)
│   ├── core/                      # Config, DB engine, security, logging
│   │   ├── config.py
│   │   ├── database.py
│   │   ├── security.py
│   │   └── logging.py
│   └── utils/                     # Small pure helpers, no I/O, no domain rules
├── tests/
│   ├── unit/                      # Services and domain, using fakes
│   └── integration/               # Real DB, API end to end
├── migrations/                    # Alembic (or framework equivalent)
├── pyproject.toml
├── .env.example                   # Committed. Real .env is gitignored.
└── README.md
```

---

## 3. Layers and the dependency rule

Services define the interfaces they need (**ports**). Infrastructure (repositories, clients, security) implements them. The domain depends on nothing.

| Layer | Owns | May import | Must not import |
|---|---|---|---|
| `domain/` | Entities, value objects, domain errors | Standard library only | Everything else in the project |
| `services/` | Use cases, business rules, transaction boundaries | `domain/`, `services/ports.py`, `utils/` | FastAPI, SQLAlchemy, httpx, `schemas/`, `models/`, `repositories/` |
| `repositories/`, `models/` | Queries, persistence, ORM ↔ domain mapping | `domain/`, `core/database`, ORM | `api/`, `schemas/`, `services/` (except ports) |
| `clients/` | External API calls behind a port | `domain/`, ports, HTTP libs | `api/`, `schemas/` |
| `schemas/` | Request/response shapes, input validation, domain → response mapping | `domain/` | `models/`, `repositories/` |
| `api/` | HTTP: parse, validate, call service, map result, status codes | `services/`, `schemas/`, `domain/errors` | `models/`, `repositories/`, raw DB sessions |
| `core/` | Settings, DB engine and session factory, hashing/JWT, logging | Libraries, ports | `api/`, `services/` logic |
| `main.py` | Create app, register routers, middleware, error handlers, lifespan | Everything (it's the composition root) | Business logic, queries |

Consequences:

- **Services never see HTTP or SQL.** No `Request` objects, no status codes, no queries, no ORM models.
- **Services never accept API schemas.** Endpoints unpack schemas into plain arguments or a domain command. This keeps the API contract and business logic independent.
- **Repositories contain no business rules.** "Is this email taken?" is a query. "Reject duplicate emails" is a rule and belongs in the service.
- **Calling external APIs from a service is fine**, but through a port (e.g. `EmailSender`), never through an HTTP client directly.

To enforce the rule in CI, use `import-linter` with a layers contract.

---

## 4. Worked example: user registration

Every file below uses the same names. Keep generated code equally consistent.

### Domain

```python
# app/domain/user.py
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

@dataclass(frozen=True)
class User:
    id: UUID
    email: str
    hashed_password: str
    created_at: datetime
```

```python
# app/domain/errors.py
class DomainError(Exception):
    """Base class for errors that represent a business rule violation."""

class EmailAlreadyExists(DomainError):
    def __init__(self, email: str):
        super().__init__(f"A user with email {email} already exists")

class UserNotFound(DomainError):
    pass
```

### Ports (interfaces the service depends on)

```python
# app/services/ports.py
from typing import Protocol, Self
from app.domain.user import User

class UserRepository(Protocol):
    async def get_by_email(self, email: str) -> User | None: ...
    async def add(self, user: User) -> None: ...

class UnitOfWork(Protocol):
    users: UserRepository
    async def __aenter__(self) -> Self: ...
    async def __aexit__(self, *exc_info) -> None: ...
    async def commit(self) -> None: ...

class PasswordHasher(Protocol):
    def hash(self, raw: str) -> str: ...
    def verify(self, raw: str, hashed: str) -> bool: ...
```

### Service

```python
# app/services/user_service.py
from collections.abc import Callable
from datetime import datetime
from uuid import uuid4

from app.domain.errors import EmailAlreadyExists
from app.domain.user import User
from app.services.ports import PasswordHasher, UnitOfWork
from app.utils.text import normalize_email
from app.utils.time import utc_now

class UserService:
    def __init__(
        self,
        uow: UnitOfWork,
        hasher: PasswordHasher,
        clock: Callable[[], datetime] = utc_now,
    ):
        self.uow = uow
        self.hasher = hasher
        self.clock = clock

    async def register(self, email: str, password: str) -> User:
        email = normalize_email(email)
        async with self.uow:
            if await self.uow.users.get_by_email(email):
                raise EmailAlreadyExists(email)
            user = User(
                id=uuid4(),
                email=email,
                hashed_password=self.hasher.hash(password),
                created_at=self.clock(),
            )
            await self.uow.users.add(user)
            await self.uow.commit()
        return user
```

All dependencies come in through the constructor, including the clock, so the service is fully testable with fakes.

### Persistence

```python
# app/models/user.py
from datetime import datetime
from uuid import UUID
from sqlalchemy import String
from sqlalchemy.orm import Mapped, mapped_column
from app.core.database import Base

class UserModel(Base):
    __tablename__ = "users"
    id: Mapped[UUID] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    hashed_password: Mapped[str]
    created_at: Mapped[datetime]
```

```python
# app/repositories/user_repository.py
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.domain.user import User
from app.models.user import UserModel

def _to_domain(row: UserModel) -> User:
    return User(
        id=row.id,
        email=row.email,
        hashed_password=row.hashed_password,
        created_at=row.created_at,
    )

class SqlAlchemyUserRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_email(self, email: str) -> User | None:
        row = await self.session.scalar(
            select(UserModel).where(UserModel.email == email)
        )
        return _to_domain(row) if row else None

    async def add(self, user: User) -> None:
        self.session.add(UserModel(
            id=user.id,
            email=user.email,
            hashed_password=user.hashed_password,
            created_at=user.created_at,
        ))
```

```python
# app/repositories/unit_of_work.py
from typing import Self
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from app.repositories.user_repository import SqlAlchemyUserRepository

class SqlAlchemyUnitOfWork:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]):
        self._session_factory = session_factory

    async def __aenter__(self) -> Self:
        self.session = self._session_factory()
        self.users = SqlAlchemyUserRepository(self.session)
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.session.rollback()  # no-op after a successful commit
        await self.session.close()

    async def commit(self) -> None:
        await self.session.commit()
```

### API contract and mapping

```python
# app/schemas/users.py
from datetime import datetime
from uuid import UUID
from pydantic import BaseModel, EmailStr, Field
from app.domain.user import User

class CreateUserRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=12, max_length=128)

class UserResponse(BaseModel):
    id: UUID
    email: str
    created_at: datetime

    @classmethod
    def from_domain(cls, user: User) -> "UserResponse":
        return cls(id=user.id, email=user.email, created_at=user.created_at)
```

Mapping locations:

- **Domain ↔ response:** in `schemas/` (as above), or `api/v1/mappers.py` if mapping gets complex.
- **ORM ↔ domain:** inside the repository module.

`UserResponse` deliberately leaves out `hashed_password`. That's the point of keeping schemas separate.

### Endpoint and wiring

```python
# app/api/v1/dependencies.py
from typing import Annotated
from fastapi import Depends
from app.core.database import session_factory
from app.core.security import BcryptPasswordHasher
from app.repositories.unit_of_work import SqlAlchemyUnitOfWork
from app.services.ports import UnitOfWork
from app.services.user_service import UserService

def get_uow() -> UnitOfWork:
    return SqlAlchemyUnitOfWork(session_factory)

def get_user_service(
    uow: Annotated[UnitOfWork, Depends(get_uow)],
) -> UserService:
    return UserService(uow=uow, hasher=BcryptPasswordHasher())

UserServiceDep = Annotated[UserService, Depends(get_user_service)]
```

```python
# app/api/v1/endpoints/users.py
from fastapi import APIRouter, status
from app.api.v1.dependencies import UserServiceDep
from app.schemas.users import CreateUserRequest, UserResponse

router = APIRouter(prefix="/users", tags=["users"])

@router.post("", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def register_user(
    payload: CreateUserRequest,
    service: UserServiceDep,
) -> UserResponse:
    user = await service.register(email=payload.email, password=payload.password)
    return UserResponse.from_domain(user)
```

The endpoint parses, delegates, and maps. It has no `if`s about business rules, no `try/except` for domain errors, and no database access.

Anti-pattern:

```python
@router.post("/users")
async def create_user(payload: CreateUserRequest, db: AsyncSession = Depends(get_db)):
    if await db.scalar(select(UserModel).where(UserModel.email == payload.email)):
        raise HTTPException(409)          # business rule in the route
    user = UserModel(**payload.model_dump())  # plaintext password, ORM in API layer
    db.add(user)
    await db.commit()
    return user                           # leaks the ORM model, including the hash
```

---

## 5. Transactions

- **The service owns the transaction boundary.** One use case is one unit of work. It either commits everything or nothing.
- **Repositories never call `commit()`.** They add, query, and flush if necessary. Committing inside a repository makes multi-repository operations non-atomic.
- A use case touching several aggregates uses several repositories on the **same** unit of work (e.g. `uow.users` and `uow.orders`).
- **Side effects outside the database** (emails, webhooks, queue messages) happen **after** a successful commit. When they must be reliable, write an outbox row in the same transaction and deliver it from a background worker.
- Light tier: session-per-request via a `get_session` dependency, with the service calling `session.commit()`. That's acceptable, but repositories still never commit.

---

## 6. Errors

- Services raise **domain errors** (`DomainError` subclasses). They never raise `HTTPException` or return status codes.
- The API layer maps domain errors to HTTP responses in one place:

```python
# app/api/errors.py
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from app.domain.errors import DomainError, EmailAlreadyExists, UserNotFound

STATUS_BY_ERROR: dict[type[DomainError], int] = {
    EmailAlreadyExists: 409,
    UserNotFound: 404,
}

async def handle_domain_error(request: Request, exc: DomainError) -> JSONResponse:
    status_code = STATUS_BY_ERROR.get(type(exc), 400)
    return JSONResponse(
        status_code=status_code,
        content={"error": type(exc).__name__, "detail": str(exc)},
    )

def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(DomainError, handle_domain_error)
```

- Unexpected exceptions are logged with a request ID and return a generic 500 without stack traces or internals.
- Use one consistent error body shape across the API.

---

## 7. Core: configuration, security, logging

```python
# app/core/config.py
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    app_name: str = "service"
    database_url: str
    jwt_secret: str
    log_level: str = "INFO"

@lru_cache
def get_settings() -> Settings:
    return Settings()  # fails fast at startup if required values are missing
```

- Commit `.env.example` with placeholder values. Add `.env` to `.gitignore`. Never generate real-looking secrets.
- `core/security.py` holds concrete implementations of security ports (`BcryptPasswordHasher`, JWT encode/decode) plus auth dependencies used by the API layer. Password hashing lives here and only here.
- `core/logging.py` configures structured logging once at startup. Add request ID middleware. No `print`.
- `core/database.py` creates the engine and `session_factory` from settings and defines the ORM `Base`.

`utils/` is only for small, pure, framework-free helpers (`normalize_email`, `utc_now`, `slugify`). Anything with I/O belongs in `core/` or `clients/`. Anything encoding a business rule belongs in a service. If `utils/` grows past a handful of modules, it's hiding a missing service.

---

## 8. Entrypoint

```python
# app/main.py
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.api.errors import register_error_handlers
from app.api.v1.router import router as v1_router
from app.core.config import get_settings
from app.core.database import engine
from app.core.logging import configure_logging

@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(get_settings().log_level)
    yield
    await engine.dispose()

def create_app() -> FastAPI:
    app = FastAPI(title=get_settings().app_name, lifespan=lifespan)
    app.include_router(v1_router, prefix="/api/v1")
    register_error_handlers(app)
    return app

app = create_app()
```

The factory makes it easy to build a fresh app per test with dependency overrides.

---

## 9. Testing, test-first

### Workflow for new behavior

1. **Write a failing unit test for the service** using fakes. This pins down the business rule before any infrastructure exists.
2. **Implement the service** until the test passes.
3. **Implement the repository** and write an integration test against a real database.
4. **Add the endpoint** and an API test covering status codes and the response shape.

When fixing a bug, first write a test that reproduces it.

### Unit tests: fakes over mocks

In-memory fakes that implement the ports are simpler and less brittle than mocks that assert call sequences.

```python
# tests/unit/test_user_service.py
import pytest
from app.domain.errors import EmailAlreadyExists
from app.services.user_service import UserService

class FakeUserRepository:
    def __init__(self):
        self.by_email = {}
    async def get_by_email(self, email):
        return self.by_email.get(email)
    async def add(self, user):
        self.by_email[user.email] = user

class FakeUnitOfWork:
    def __init__(self):
        self.users = FakeUserRepository()
        self.committed = False
    async def __aenter__(self):
        return self
    async def __aexit__(self, *exc_info):
        pass
    async def commit(self):
        self.committed = True

class FakeHasher:
    def hash(self, raw):
        return f"hashed:{raw}"
    def verify(self, raw, hashed):
        return hashed == f"hashed:{raw}"

async def test_register_hashes_password_and_commits():
    uow = FakeUnitOfWork()
    user = await UserService(uow, FakeHasher()).register("a@example.com", "correct-horse-battery")
    assert user.hashed_password == "hashed:correct-horse-battery"
    assert uow.committed

async def test_register_rejects_duplicate_email_case_insensitively():
    service = UserService(FakeUnitOfWork(), FakeHasher())
    await service.register("a@example.com", "correct-horse-battery")
    with pytest.raises(EmailAlreadyExists):
        await service.register("A@Example.com", "another-long-password")
```

Set `asyncio_mode = "auto"` for pytest-asyncio in `pyproject.toml`.

### Integration tests

- **Repositories:** run against a real database via `testcontainers` (Postgres), with migrations applied. Don't use SQLite as a stand-in for Postgres, because the behavior differs.
- **API:** use `httpx.AsyncClient` with `ASGITransport(app=create_app())`. Override dependencies with `app.dependency_overrides` where needed.
- Isolate each test: use a transaction rolled back per test, or truncate tables between tests.

---

## 10. Other frameworks

Apply the same principles with idiomatic names. Don't port the Python folder layout literally.

| Concept | Django | NestJS | Spring Boot | .NET | Go |
|---|---|---|---|---|---|
| API layer | Views / DRF viewsets | Controllers | `@RestController` | Controllers or Minimal APIs | `internal/http` handlers |
| Schemas | DRF serializers | DTOs + `class-validator` | Request/response records | Request/response records | Request/response structs |
| Services | `services.py` per app | `@Injectable` providers | `@Service` | Application services | `internal/service` |
| Repositories | Optional: managers/querysets are often enough | TypeORM/Prisma repositories | Spring Data interfaces | EF Core DbContext (often enough) | `internal/store`, interfaces defined in the consuming package |
| Unit of work | `transaction.atomic()` in services | `DataSource.transaction()` / Prisma `$transaction` | `@Transactional` on service methods | `DbContext.SaveChanges` / transactions | `sql.Tx` passed through a store method |
| DI | Constructor args / module-level factories | Built-in | Built-in | Built-in | Constructor functions, wired in `cmd/` |

Framework notes:

- **Django:** The ORM is Active Record, and fighting it is costly. Keep services for business logic and serializers for contracts, but skip repository abstractions unless there's a concrete reason.
- **.NET:** `DbContext` is already a repository and unit of work. Only wrap it when you need a testing seam.
- **Go:** Keep packages small, define interfaces where they're used, and avoid a `utils` package.

---

## 11. Review checklist

When reviewing or generating code, check:

- [ ] Routes only parse, delegate, map, and return. No business rules and no DB access.
- [ ] Services import no web framework, ORM, or HTTP client, and don't accept API schemas.
- [ ] Services receive all dependencies (repositories, clients, hasher, clock) through constructors.
- [ ] Repositories implement ports, contain no business rules, and never commit.
- [ ] Each use case has one clear transaction boundary. External side effects happen after commit.
- [ ] Services raise domain errors, which are mapped to HTTP in a single place.
- [ ] Response schemas never expose ORM models or sensitive fields.
- [ ] Configuration is centralized, validated at startup, and has no committed secrets.
- [ ] New behavior has a service unit test using fakes. Persistence has an integration test.
- [ ] Names are consistent across layers (the method a service calls exists on the port).
- [ ] The structure is proportionate to the project size (see section 1).
