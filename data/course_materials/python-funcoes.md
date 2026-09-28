# Python Avançado: Funções

## 1. Introdução a Funções

Uma função é um bloco de código reutilizável que realiza uma tarefa específica. Funções ajudam a:
- Evitar repetição de código (DRY - Don't Repeat Yourself)
- Organizar código em partes lógicas
- Facilitar testes e manutenção
- Melhorar legibilidade

```python
# Função simples
def saudar():
    print("Olá, mundo!")

saudar()  # Chama a função
saudar()  # Pode ser chamada múltiplas vezes
```

---

## 2. Definindo Funções com def

### 2.1 Sintaxe Básica

```python
def nome_funcao(parametro1, parametro2):
    """Docstring: descrição do que a função faz"""
    # corpo da função
    return resultado
```

**Componentes:**
- `def`: palavra-chave para definir função
- `nome_funcao`: identificador único
- `(parametro1, parametro2)`: parâmetros opcionais
- `"""docstring"""`: documentação da função
- `return`: valor que a função retorna

### 2.2 Exemplo Básico

```python
def calcular_quadrado(numero):
    """Calcula o quadrado de um número"""
    resultado = numero ** 2
    return resultado

quadrado = calcular_quadrado(5)
print(quadrado)  # 25
```

### 2.3 Funções sem Retorno

Se uma função não tem `return`, ela retorna `None`.

```python
def exibir_informacao(nome, idade):
    print(f"{nome} tem {idade} anos")

exibir_informacao("Carlos", 30)  # Exibe a mensagem
resultado = exibir_informacao("Carlos", 30)
print(resultado)  # None
```

---

## 3. Parâmetros e Argumentos

### 3.1 Parâmetros Posicionais

Os argumentos são passados na ordem definida.

```python
def somar(a, b):
    return a + b

print(somar(3, 5))   # 8
print(somar(10, 20)) # 30
```

**Ordem importa:**
```python
def subtrair(a, b):
    return a - b

print(subtrair(10, 3))  # 7
print(subtrair(3, 10))  # -7 (diferente!)
```

### 3.2 Parâmetros Nomeados

Passar argumentos com o nome do parâmetro deixa a intenção clara.

```python
def criar_conta(usuario, senha, email):
    print(f"Criando conta: {usuario}, {email}, senha: {len(senha)} caracteres")

# Posicional
criar_conta("alice", "123456", "alice@email.com")

# Nomeado
criar_conta(usuario="bob", email="bob@email.com", senha="abcdef")

# Misto (posicional depois nomeado)
criar_conta("carlos", email="carlos@email.com", senha="xyz789")
```

### 3.3 Parâmetros Padrão (Default)

Atribuem valores padrão se o argumento não for fornecido.

```python
def saudar(nome="Visitante"):
    """Sauda o usuário"""
    print(f"Olá, {nome}!")

saudar()              # Olá, Visitante!
saudar("Maria")       # Olá, Maria!
saudar(nome="João")   # Olá, João!
```

**Exemplo prático:**
```python
def criar_arquivo(nome, extensao=".txt"):
    """Cria um arquivo com extensão padrão"""
    return f"{nome}{extensao}"

print(criar_arquivo("relatorio"))        # relatorio.txt
print(criar_arquivo("dados", ".csv"))    # dados.csv
print(criar_arquivo("script", ".py"))    # script.py
```

**Importante:** Parâmetros com valor padrão devem vir DEPOIS dos sem valor.

```python
# ✅ Correto
def funcao(obrigatorio, opcional="padrão"):
    pass

# ❌ Errado
def funcao(opcional="padrão", obrigatorio):
    pass
```

### 3.4 *args (Número Variável de Argumentos)

Permite passar múltiplos argumentos posicionais.

```python
def somar_numeros(*numeros):
    """Soma qualquer quantidade de números"""
    total = 0
    for numero in numeros:
        total += numero
    return total

print(somar_numeros(1, 2, 3))           # 6
print(somar_numeros(10, 20, 30, 40))    # 100
print(somar_numeros())                  # 0
```

**Como funciona:**
```python
def exibir_args(*args):
    print(f"Tipo: {type(args)}")  # <class 'tuple'>
    print(f"Valores: {args}")
    print(f"Quantidade: {len(args)}")

exibir_args(1, 2, 3)
# Tipo: <class 'tuple'>
# Valores: (1, 2, 3)
# Quantidade: 3
```

### 3.5 **kwargs (Argumentos Nomeados Variáveis)

Permite passar argumentos nomeados arbitrários como um dicionário.

```python
def criar_perfil(**kwargs):
    """Cria perfil com informações variáveis"""
    for chave, valor in kwargs.items():
        print(f"{chave}: {valor}")

criar_perfil(nome="Alice", idade=28, cidade="São Paulo", profissao="Engenheira")
# nome: Alice
# idade: 28
# cidade: São Paulo
# profissao: Engenheira
```

**Exemplo prático:**
```python
def fazer_pedido(**kwargs):
    pedido = {
        "cliente": kwargs.get("cliente", "Anônimo"),
        "itens": kwargs.get("itens", []),
        "endereco": kwargs.get("endereco", "A definir"),
        "telefone": kwargs.get("telefone", "não informado")
    }
    return pedido

resultado = fazer_pedido(
    cliente="João",
    itens=["pizza", "refrigerante"],
    endereco="Rua Principal, 123"
)
print(resultado)
```

### 3.6 Combinando *args e **kwargs

```python
def funcao_completa(a, b, *args, **kwargs):
    """
    a, b: argumentos obrigatórios
    *args: argumentos posicionais variáveis
    **kwargs: argumentos nomeados variáveis
    """
    print(f"a: {a}")
    print(f"b: {b}")
    print(f"args: {args}")
    print(f"kwargs: {kwargs}")

funcao_completa(1, 2, 3, 4, 5, chave1="valor1", chave2="valor2")
# a: 1
# b: 2
# args: (3, 4, 5)
# kwargs: {'chave1': 'valor1', 'chave2': 'valor2'}
```

---

## 4. Retornando Valores

### 4.1 Return Simples

```python
def multiplicar(a, b):
    return a * b

resultado = multiplicar(4, 5)
print(resultado)  # 20
```

### 4.2 Retornando Múltiplos Valores

```python
def dividir_com_resto(dividendo, divisor):
    quociente = dividendo // divisor
    resto = dividendo % divisor
    return quociente, resto  # Retorna uma tupla

q, r = dividir_com_resto(17, 5)
print(f"Quociente: {q}, Resto: {r}")  # Quociente: 3, Resto: 2
```

### 4.3 Return Antecipado

Sair da função antes do final.

```python
def validar_idade(idade):
    if idade < 0:
        print("Idade não pode ser negativa")
        return False
    
    if idade < 18:
        print("Menor de idade")
        return False
    
    print("Maior de idade")
    return True

validar_idade(-5)   # Menor de idade
validar_idade(15)   # Menor de idade
validar_idade(25)   # Maior de idade
```

---

## 5. Escopo de Variáveis

### 5.1 Escopo Local vs Global

**Local:** variável definida dentro de uma função

```python
def funcao():
    x = 10  # Escopo local
    print(x)  # 10

funcao()
print(x)  # ❌ NameError: x não existe fora da função
```

**Global:** variável definida fora de qualquer função

```python
y = 5  # Escopo global

def funcao():
    print(y)  # 5 (pode acessar variável global)

funcao()
```

### 5.2 Modificando Variáveis Globais

```python
contador = 0

def incrementar():
    global contador  # Declara que quer usar a global
    contador += 1

incrementar()
incrementar()
print(contador)  # 2
```

**Cuidado:** modificar global pode levar a bugs. Preferir retornar valores.

```python
# ❌ Evitar
contador = 0
def incrementar():
    global contador
    contador += 1

# ✅ Preferir
def incrementar(valor):
    return valor + 1

contador = 0
contador = incrementar(contador)
```

### 5.3 Escopo Local Aninhado

Funções dentro de funções.

```python
def funcao_externa():
    x = "externa"
    
    def funcao_interna():
        x = "interna"
        print(x)
    
    funcao_interna()
    print(x)

funcao_externa()
# interna
# externa
```

---

## 6. Funções como Objetos de Primeira Classe

Em Python, funções são objetos e podem ser:
- Atribuídas a variáveis
- Passadas como argumentos
- Retornadas por outras funções

### 6.1 Atribuir Função a Variável

```python
def saudacao(nome):
    return f"Olá, {nome}!"

funcao_saudacao = saudacao  # Atribui a função a uma variável
print(funcao_saudacao("Maria"))  # Olá, Maria!
```

### 6.2 Passar Função como Argumento

```python
def aplicar_operacao(a, b, operacao):
    """Aplica uma operação a dois números"""
    return operacao(a, b)

def somar(x, y):
    return x + y

def multiplicar(x, y):
    return x * y

print(aplicar_operacao(5, 3, somar))        # 8
print(aplicar_operacao(5, 3, multiplicar))  # 15
```

### 6.3 Retornar Função

```python
def criar_multiplicador(fator):
    """Retorna uma função que multiplica por fator"""
    def multiplicar(numero):
        return numero * fator
    return multiplicar

vezes_2 = criar_multiplicador(2)
vezes_3 = criar_multiplicador(3)

print(vezes_2(5))  # 10
print(vezes_3(5))  # 15
```

---

## 7. Decoradores

Um decorador é uma função que modifica o comportamento de outra função.

### 7.1 Decorador Simples

```python
def meu_decorador(funcao):
    def wrapper():
        print("Antes da função")
        funcao()
        print("Depois da função")
    return wrapper

@meu_decorador
def saudar():
    print("Olá!")

saudar()
# Antes da função
# Olá!
# Depois da função
```

### 7.2 Decorador com Argumentos

```python
def decorador_timer(funcao):
    import time
    def wrapper(*args, **kwargs):
        inicio = time.time()
        resultado = funcao(*args, **kwargs)
        fim = time.time()
        print(f"Tempo de execução: {fim - inicio:.2f} segundos")
        return resultado
    return wrapper

@decorador_timer
def operacao_lenta():
    import time
    time.sleep(1)
    print("Pronto!")

operacao_lenta()
```

---

## 8. Lambdas (Funções Anônimas)

Funções pequenas definidas em uma linha.

### 8.1 Sintaxe

```python
lambda argumentos: expressao

# Exemplo
quadrado = lambda x: x ** 2
print(quadrado(5))  # 25
```

### 8.2 Lambdas com map()

```python
numeros = [1, 2, 3, 4, 5]
quadrados = list(map(lambda x: x ** 2, numeros))
print(quadrados)  # [1, 4, 9, 16, 25]
```

### 8.3 Lambdas com filter()

```python
numeros = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
pares = list(filter(lambda x: x % 2 == 0, numeros))
print(pares)  # [2, 4, 6, 8, 10]
```

### 8.4 Lambdas com sorted()

```python
pessoas = [
    {"nome": "Alice", "idade": 28},
    {"nome": "Bob", "idade": 25},
    {"nome": "Carlos", "idade": 30}
]

ordenado = sorted(pessoas, key=lambda p: p["idade"])
for pessoa in ordenado:
    print(pessoa["nome"], pessoa["idade"])
# Bob 25
# Alice 28
# Carlos 30
```

---

## 9. Documentação de Funções (Docstrings)

Docstrings descrevem o que a função faz.

```python
def calcular_media(notas):
    """
    Calcula a média aritmética de um conjunto de notas.
    
    Args:
        notas (list): Lista de notas (números)
    
    Returns:
        float: A média das notas
    
    Raises:
        ValueError: Se a lista estiver vazia
    
    Example:
        >>> calcular_media([7.0, 8.5, 9.0])
        8.166666666666666
    """
    if not notas:
        raise ValueError("Lista de notas não pode estar vazia")
    return sum(notas) / len(notas)

# Acessar docstring
print(calcular_media.__doc__)
help(calcular_media)
```

---

## 10. Type Hints (Dicas de Tipo)

Indicam os tipos esperados dos argumentos e retorno.

```python
def somar(a: int, b: int) -> int:
    """Soma dois inteiros"""
    return a + b

def saudacao(nome: str, sobrenome: str = "Silva") -> str:
    """Retorna uma saudação"""
    return f"Olá, {nome} {sobrenome}!"

# Python não força os tipos, mas IDEs usam para validação
print(saudacao("João"))  # Olá, João Silva!
```

---

## 11. Exercícios Práticos

### Exercício 1: Validador de Senha
Crie uma função que:
1. Receba uma senha como argumento
2. Retorne True se tiver:
   - Mínimo 8 caracteres
   - Pelo menos uma letra maiúscula
   - Pelo menos um número
3. Retorne False caso contrário

### Exercício 2: Calculadora Flexível
Crie uma função que:
1. Receba dois números e uma operação ("+", "-", "*", "/")
2. Retorne o resultado
3. Trate divisão por zero

### Exercício 3: Processador de Lista
Crie uma função que:
1. Receba uma lista de números
2. Retorne um dicionário com:
   - Soma
   - Média
   - Maior valor
   - Menor valor
   - Quantidade de elementos

**Dica:** Use `sum()`, `len()`, `max()`, `min()`

### Exercício 4: Decorador de Log
Crie um decorador que:
1. Registre o nome da função chamada
2. Registre os argumentos passados
3. Registre o resultado retornado

---

## 12. Pontos-Chave para Lembrar

✅ **def** define uma função  
✅ **return** retorna um valor (opcional)  
✅ **Parâmetros padrão** simplificam o uso  
✅ ***args** para argumentos variáveis  
✅ ****kwargs** para argumentos nomeados  
✅ **Escopo local** vs **global**  
✅ **Funções são objetos** em Python  
✅ **Lambdas** para funções simples  
✅ **Docstrings** documentam intenção  
✅ **Type hints** melhoram clareza  

---

## 13. Referências

- [Documentação Python - Funções](https://docs.python.org/3/tutorial/controlflow.html#defining-functions)
- [Real Python - Functions](https://realpython.com/defining-your-own-python-function/)
- [Real Python - *args and **kwargs](https://realpython.com/args-and-kwargs-in-python/)
