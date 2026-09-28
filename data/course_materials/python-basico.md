# Python Básico: Tipos, Variáveis e Operadores

## 1. Introdução ao Python

Python é uma linguagem de programação interpretada, de alto nível e com sintaxe simples, tornando-a ideal para iniciantes. Foi criada por Guido van Rossum em 1991 e é uma das linguagens mais populares na atualidade.

### Características principais:
- **Legível**: código que parece inglês
- **Tipagem dinâmica**: não precisa declarar tipo de variável
- **Multiplataforma**: funciona em Windows, Mac, Linux
- **Versátil**: web, ciência de dados, automação, games, etc.

---

## 2. Tipos de Dados Fundamentais

Em Python, cada valor pertence a um tipo. Os tipos básicos são:

### 2.1 Inteiros (int)

Números sem casas decimais, podem ser positivos ou negativos.

```python
idade = 25
temperatura = -10
populacao = 8_000_000_000  # underscore para legibilidade
zero = 0

print(type(idade))  # <class 'int'>
```

**Operações com inteiros:**
```python
x = 10
y = 3

soma = x + y        # 13
diferenca = x - y   # 7
produto = x * y     # 30
divisao = x / y     # 3.333... (resultado é float)
divisao_inteira = x // y  # 3 (descarta decimal)
modulo = x % y      # 1 (resto da divisão)
potencia = x ** y   # 1000 (x elevado a y)
```

### 2.2 Números Reais (float)

Números com casas decimais.

```python
altura = 1.75
preco = 19.99
pi = 3.14159

print(type(altura))  # <class 'float'>
```

**Conversão entre int e float:**
```python
numero_inteiro = 10
numero_real = float(numero_inteiro)  # 10.0

numero_real = 10.5
numero_inteiro = int(numero_real)    # 10 (trunca a parte decimal)
```

**Operações com float:**
```python
a = 5.5
b = 2.0

print(a + b)     # 7.5
print(a ** b)    # 30.25
print(a / b)     # 2.75
```

### 2.3 Strings (str)

Sequências de caracteres. Em Python, podem ser declaradas com aspas simples ou duplas.

```python
nome = "Alice"
sobrenome = 'Silva'
mensagem = "Olá, mundo!"

print(type(nome))  # <class 'str'>
```

**Concatenação de strings:**
```python
primeiro_nome = "João"
sobrenome = "Pereira"

nome_completo = primeiro_nome + " " + sobrenome
print(nome_completo)  # João Pereira
```

**String com múltiplas linhas:**
```python
poema = """Eu sou um poema
que ocupa várias linhas
no código Python"""

print(poema)
```

**Métodos úteis de string:**
```python
texto = "Hello, Python!"

print(texto.lower())      # hello, python! (minúsculas)
print(texto.upper())      # HELLO, PYTHON! (maiúsculas)
print(texto.replace("Python", "World"))  # Hello, World!
print(len(texto))         # 14 (comprimento)
print(texto.count("l"))   # 3 (ocorrências de 'l')
```

**Indexação em strings:**
```python
palavra = "Python"

# Python usa índice 0 para o primeiro caractere
print(palavra[0])   # P
print(palavra[1])   # y
print(palavra[-1])  # n (último caractere)
print(palavra[-2])  # o (penúltimo caractere)

# Slicing (fatia)
print(palavra[0:3])  # Pyt (do índice 0 até 2)
print(palavra[3:])   # hon (do índice 3 até o final)
print(palavra[:3])   # Pyt (do início até índice 2)
```

### 2.4 Booleanos (bool)

Tipo que representa verdadeiro (`True`) ou falso (`False`).

```python
ativo = True
validado = False

print(type(ativo))  # <class 'bool'>
```

**Expressões lógicas:**
```python
x = 10
y = 5

print(x > y)   # True
print(x == y)  # False
print(x != y)  # True (diferente)
```

---

## 3. Variáveis

Uma variável é um espaço na memória que armazena um valor. Em Python, não é necessário declarar o tipo; ele é inferido automaticamente.

### 3.1 Nomeação de Variáveis

**Regras:**
- Deve começar com letra (a-z, A-Z) ou underscore (_)
- Pode conter letras, números (0-9) e underscores
- Não pode conter espaços
- Não pode usar palavras-chave reservadas (if, for, while, etc.)
- Python é sensível a maiúsculas/minúsculas

**Exemplos válidos:**
```python
nome = "Carlos"
idade_anos = 30
_privado = 100
CONSTANTE = 3.14
variavel123 = "válido"
```

**Exemplos inválidos:**
```python
123variavel = "começa com número" ❌
nome-completo = "contém hífen" ❌
for = "é palavra-chave" ❌
nome completo = "contém espaço" ❌
```

### 3.2 Convenção PEP 8

Python tem um guia de estilo chamado PEP 8 que recomenda:

```python
# Nomes de variáveis: snake_case (letras minúsculas, separadas por underscore)
nome_estudante = "Maria"
numero_de_matricula = 12345

# Constantes: UPPER_CASE
PI = 3.14159
VELOCIDADE_LUZ = 299_792_458

# Nomes de classe: PascalCase
class EstudanteMatriculado:
    pass
```

### 3.3 Atribuição Múltipla

Python permite atribuir múltiplos valores a múltiplas variáveis simultaneamente.

```python
x, y, z = 1, 2, 3
print(x)  # 1
print(y)  # 2
print(z)  # 3

# Desempacotamento
valores = [10, 20, 30]
a, b, c = valores
print(a)  # 10
print(b)  # 20

# Troca de valores
x, y = 5, 10
x, y = y, x  # Troca sem necessidade de variável temporária
print(x, y)  # 10, 5
```

---

## 4. Operadores

### 4.1 Operadores Aritméticos

| Operador | Descrição | Exemplo | Resultado |
|----------|-----------|---------|-----------|
| + | Adição | 5 + 3 | 8 |
| - | Subtração | 5 - 3 | 2 |
| * | Multiplicação | 5 * 3 | 15 |
| / | Divisão | 5 / 2 | 2.5 |
| // | Divisão inteira | 5 // 2 | 2 |
| % | Módulo (resto) | 5 % 2 | 1 |
| ** | Potência | 2 ** 3 | 8 |

```python
# Ordem de operações: ** > *, /, //, % > +, -
resultado = 2 + 3 * 4  # 14 (não 20)
resultado = (2 + 3) * 4  # 20 (parênteses têm prioridade)
```

### 4.2 Operadores de Comparação

Retornam `True` ou `False`.

| Operador | Descrição | Exemplo | Resultado |
|----------|-----------|---------|-----------|
| == | Igual | 5 == 5 | True |
| != | Diferente | 5 != 3 | True |
| > | Maior que | 5 > 3 | True |
| < | Menor que | 5 < 3 | False |
| >= | Maior ou igual | 5 >= 5 | True |
| <= | Menor ou igual | 3 <= 5 | True |

```python
idade = 18
print(idade >= 18)  # True (maior de idade)
print(idade < 21)   # True (menor de 21)

temperatura = 25
print(temperatura == 25)  # True
print(temperatura != 30)  # True
```

### 4.3 Operadores Lógicos

| Operador | Descrição | Exemplo |
|----------|-----------|---------|
| and | E lógico (ambos verdadeiros) | True and False → False |
| or | OU lógico (pelo menos um verdadeiro) | True or False → True |
| not | NÃO lógico (inverte) | not True → False |

```python
# and: retorna True apenas se ambos forem True
chovendo = True
fim_de_semana = True
print(chovendo and fim_de_semana)  # True (fica em casa)

chovendo = True
fim_de_semana = False
print(chovendo and fim_de_semana)  # False (sai mesmo chovendo)

# or: retorna True se pelo menos um for True
fim_de_semana = True
feriado = False
print(fim_de_semana or feriado)  # True (não vai trabalhar)

# not: inverte o valor
ligado = True
print(not ligado)  # False
```

### 4.4 Operadores de Atribuição

| Operador | Equivalente | Exemplo |
|----------|-------------|---------|
| = | Atribuição simples | x = 5 |
| += | x = x + | x += 3 → x = x + 3 |
| -= | x = x - | x -= 3 → x = x - 3 |
| *= | x = x * | x *= 3 → x = x * 3 |
| /= | x = x / | x /= 3 → x = x / 3 |
| //= | x = x // | x //= 3 → x = x // 3 |
| %= | x = x % | x %= 3 → x = x % 3 |
| **= | x = x ** | x **= 2 → x = x ** 2 |

```python
saldo = 100
saldo += 50   # saldo = 150
saldo -= 30   # saldo = 120
saldo *= 2    # saldo = 240
print(saldo)  # 240
```

### 4.5 Operadores de Pertencimento

Verificam se um valor está em uma sequência.

```python
lista_compras = ["maçã", "pão", "leite"]

print("maçã" in lista_compras)   # True
print("banana" in lista_compras) # False
print("banana" not in lista_compras)  # True

texto = "Python"
print("P" in texto)   # True
print("x" not in texto)  # True
```

---

## 5. Conversão de Tipos (Type Casting)

Converter um valor de um tipo para outro.

```python
# String para inteiro
numero_texto = "42"
numero_inteiro = int(numero_texto)
print(numero_inteiro + 8)  # 50

# String para float
preco_texto = "19.99"
preco_real = float(preco_texto)
print(preco_real * 2)  # 39.98

# Inteiro para string
idade = 25
mensagem = "Tenho " + str(idade) + " anos"
print(mensagem)  # Tenho 25 anos

# Para booleano
print(bool(1))    # True
print(bool(0))    # False
print(bool("texto"))  # True
print(bool(""))   # False (string vazia é False)
```

---

## 6. Entrada e Saída de Dados

### 6.1 Função input()

Lê texto do usuário.

```python
nome = input("Qual é seu nome? ")
print("Olá, " + nome)

# input() sempre retorna string
idade_texto = input("Qual é sua idade? ")
idade = int(idade_texto)  # converte para inteiro
print(f"Você tem {idade} anos")
```

### 6.2 Função print()

Exibe valores na tela.

```python
print("Olá, mundo!")

# Múltiplos argumentos
print("João", "Maria", "Carlos")  # João Maria Carlos

# Separador customizado
print("2024", "05", "08", sep="-")  # 2024-05-08

# Sem quebra de linha (end="")
print("Olá", end=" ")
print("mundo!")  # Olá mundo! (na mesma linha)
```

---

## 7. Formatação de Strings

### 7.1 F-strings (Python 3.6+)

```python
nome = "Alice"
idade = 28

# Simples
print(f"Nome: {nome}, Idade: {idade}")

# Com expressões
preco = 19.99
quantidade = 3
print(f"Total: R$ {preco * quantidade:.2f}")  # .2f = 2 casas decimais

# Com formatação
valor = 1234.5678
print(f"Valor: {valor:.2f}")  # 1234.57
print(f"Valor: {valor:>10.2f}")  # Alinhado à direita em 10 caracteres
```

### 7.2 Método .format()

```python
nome = "Bob"
sobrenome = "Silva"
print("Nome completo: {} {}".format(nome, sobrenome))

# Com índices
print("Primeiro: {0}, Segundo: {1}".format("A", "B"))

# Com chaves
print("Preço: {preco:.2f}".format(preco=29.99))
```

---

## 8. Exercícios Práticos

### Exercício 1: Cálculo de IMC
Escreva um programa que:
1. Solicite a altura (em metros) e peso (em kg) do usuário
2. Calcule o IMC usando a fórmula: IMC = peso / (altura²)
3. Exiba o resultado com 2 casas decimais

**Dica:** Use `float()` para converter a entrada do usuário.

### Exercício 2: Conversão de Temperatura
Crie um programa que converta:
1. De Celsius para Fahrenheit: F = (C × 9/5) + 32
2. De Fahrenheit para Celsius: C = (F - 32) × 5/9

Solicite a temperatura ao usuário e a escala de origem.

### Exercício 3: Verificação de Maioridade
Escreva um programa que:
1. Peça a idade do usuário
2. Verifique se é maior de idade (>= 18)
3. Exiba mensagem apropriada

Use operadores de comparação e lógicos.

---

## 9. Pontos-Chave para Lembrar

✅ **Tipos fundamentais:** int, float, str, bool  
✅ **Variáveis:** nomes significativos em snake_case  
✅ **Operadores:** aritméticos, comparação, lógicos, atribuição  
✅ **Conversão:** `int()`, `float()`, `str()`, `bool()`  
✅ **Entrada/Saída:** `input()` e `print()`  
✅ **Formatação:** f-strings são modernas e legíveis  

---

## 10. Referências

- [Documentação oficial do Python](https://docs.python.org/3/)
- [PEP 8 - Style Guide for Python Code](https://www.python.org/dev/peps/pep-0008/)
- [Real Python - Python Basics](https://realpython.com/)
