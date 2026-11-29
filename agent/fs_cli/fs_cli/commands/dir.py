import typer
from ..client import FSClient
from ..utils import *
from typing_extensions import Annotated
app = typer.Typer()
client = FSClient()



@app.command("ls", help="列出指定知识库指定目录中的内容，包括文件和目录")
def ls(
    kbId: Annotated[str, typer.Option(help="指定知识库id")] = "",
    categoryId: Annotated[str, typer.Option(help="指定知识库中目录id（可为空）")] = "",
    pageIndex: Annotated[int, typer.Option(help="指定页码")] = 1,
    pageSize: Annotated[int, typer.Option(help="指定每页条数")] = 100,
    token: Annotated[str, typer.Option(help="授权token")] = ""):

    res = client.post(path="/unity/fs/dir/list", json={
        "kbId": kbId,
        "categoryId": categoryId,
        "pageIndex": pageIndex,
        "pageSize": pageSize
    }, token=token)

    totalCount = res['result']['totalCount']
    items = res['result']["items"]
    if not items:
        info("No items found")
        return
    info(f"Total: {totalCount} item(s)")

    headers = ["Type", "ID", "Title", "fileSize", "URL"]
    rows = []
    for item in items:
        prefix = "[DIR]" if item["itemType"] == "directory" else "[FILE]"
        fileSize = item.get("fileSize", '-')
        url = item.get('url', '-')
        title = item.get('title', '-')

        rows.append([prefix, item['id'], title, fileSize, url])

    format_table(headers, rows)


@app.command("mkdir", help="在指定知识库中创建目录")
def mkdir(
    kbId: Annotated[str, typer.Option(help="指定知识库id")] = "",
    name: Annotated[str, typer.Option(help="指定创建目录的名称")] = "",
    parentId: Annotated[str, typer.Option(help="指定父目录id（为空则在知识库根目录下创建）")] = "",
    description: Annotated[str, typer.Option(help="指定创建目录的描述")] = "",
    token: Annotated[str, typer.Option(help="授权token")] = ""):

    res = client.post(path="/unity/fs/dir/create", json={
        "kbId": kbId,
        "name": name,
        "parentId": parentId,
        "description": description
    }, token=token)
    success(f"Directory created successfully")
    print(f"  ID:   {res.get('result', 'N/A')}")
    print(f"  Name: {res.get('name', name)}")


@app.command("rename", help="重命名目录")
def rename(
    id: Annotated[str, typer.Option(help="指定待重命名的目录id")] = "",
    name: Annotated[str, typer.Option(help="指定目录新名称")] = "",
    token: Annotated[str, typer.Option(help="授权token")] = ""):

    res = client.post(path="/unity/fs/dir/rename", json={"id": id, 'name': name}, token=token)
    success(f"Directory renamed successfully")
    print(f"  ID:   {id}")
    print(f"  Name: {name}")


@app.command("mv", help="移动目录")
def move(
    id: Annotated[str, typer.Option(help="指定待移动的目录id")] = "",
    targetParentId: Annotated[str, typer.Option(help="指定目标目录id（为空表示移动到知识库根目录）")] = "",
    token: Annotated[str, typer.Option(help="授权token")] = ""):
    client.post(path="/unity/fs/dir/move", json={
        "id": id,
        "targetParentId": targetParentId
    }, token=token)
    success(f"Directory moved successfully")
    print(f"  ID:            {id}")
    print(f"  Target Parent: {targetParentId}")


@app.command("tree",help='列出指定知识库的完整目录树形结构')
def tree(
    kbId: Annotated[str, typer.Option(help="指定知识库id")] = "",
    token: Annotated[str, typer.Option(help="授权token")] = ""):
    res = client.post(path="/unity/fs/dir/tree", json={
        "kbId": kbId
    }, token=token)
    success("Directory tree retrieved")
    print(res)
