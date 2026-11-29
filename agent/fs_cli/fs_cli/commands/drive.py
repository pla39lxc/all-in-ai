import typer
from ..client import FSClient
from ..utils import *
from typing_extensions import Annotated
app = typer.Typer()
client = FSClient()



@app.command("ls", help="列出知识库")
def list_drive(
    name: Annotated[str, typer.Option(help="按知识库完整名称精确过滤")] = "",
    type: Annotated[int, typer.Option(help="知识库类型: 1-个人, 2-公共")] = 2,
    keyword: Annotated[str, typer.Option(help="搜索关键词（模糊匹配名称）")] = "",
    isPublic: Annotated[bool, typer.Option("--is-public/--private", help="是否公开")] = True,
    token: Annotated[str, typer.Option(help="授权token")] = ""):

    res = client.post(path="/unity/fs/drive/list", json={
        "name": name,
        "type": type,
        "keyword": keyword,
        "isPublic": isPublic
    }, token=token)

    headers = ["ID", "Name", "Description", "Public"]
    rows = []
    for d in res:
        rows.append([
            d['id'],
            d['name'],
            d['description'] if d['description'] else '-',
            "Yes" if d['isPublic'] else "No"
        ])

    format_table(headers, rows)
    print(f"\n{Colors.BLUE}Total: {len(res)} drive(s){Colors.END}")


@app.command("create", help="创建知识库")
def create(
    name: Annotated[str, typer.Option(help="指定创建知识库的名称")] = "",
    description: Annotated[str, typer.Option(help="指定创建知识库的描述")] = "",
    type: Annotated[int, typer.Option(help="指定创建知识库的类型: 1-个人, 2-公共")] = 2,
    isPublic: Annotated[bool, typer.Option("--is-public/--private", help="是否公开")] = True,
    token: Annotated[str, typer.Option(help="授权token")] = ""):

    res = client.post(path="/unity/fs/drive/create", json={
        "name": name,
        "description": description,
        "type": type,
        "isPublic": isPublic
    }, token=token)
    success(f"Drive created successfully")
    print(f"  ID:          {res.get('result', 'N/A')}")
    print(f"  Name:        {res.get('name', name)}")
    print(f"  Description: {res.get('description', description)}")
    print(f"  Public:      {res.get('isPublic', isPublic)}")


@app.command("update", help="更新知识库")
def update(
    id: Annotated[str, typer.Option(help="指定待更新知识库的id")] = "",
    description: Annotated[str, typer.Option(help="指定更新之后知识库的描述")] = "",
    name: Annotated[str, typer.Option(help="指定更新之后知识库的名称")] = "",
    token: Annotated[str, typer.Option(help="授权token")] = ""):
    res = client.post(path="/unity/fs/drive/update", json={
        "id": id,
        "name": name,
        "description": description}, token=token)
    success(f"Drive updated successfully")
